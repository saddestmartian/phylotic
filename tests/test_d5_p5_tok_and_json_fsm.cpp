// Track D5 + P5 Comprehensive C++/CUDA Unit & Benchmark Test (`test_d5_p5_tok_and_json_fsm.cpp`)
//
// Covers:
//   1. P5 Parallel & Streaming BPE Tokenization (`include/optc/tokenizer.hpp`):
//      - 100% bit-identical parity vs serial `encode()` on >= 256 KiB multi-language UTF-8 / code /
//        JSON / special-token stress inputs AND newline-free minified JSON across Qwen4, Muse, Tekken.
//      - `encode_streaming(...)` exact chunk concatenation parity + early cancellation.
//      - Wall-clock serial vs parallel speedup benchmark (ms).
//   2. OpenAI `response_format` Request Parsing (`include/optc/http_server.hpp`, `model_runner.hpp`):
//      - `text`, `json_object`, `json_schema` (strict true/false), omitted/null, HTTP 400 malformed rejection.
//      - Live loopback HTTP server 400/200 integration checks.
//   3. Zero-Dependency `TVD=0` JSON Schema FSM (`include/optc/json_schema_fsm.hpp`):
//      - `JsonObject` + full practical JSON Schema subset (`type`, type arrays, `nullable`,
//        `properties`, `required`, `additionalProperties`, `items`, `prefixItems`, `minItems`/`maxItems`,
//        `minLength`/`maxLength` UTF-8 codepoints, `enum`, `const`, `anyOf`, exact `oneOf`, `$defs`/`$ref`
//        including recursive `$ref`!).
//      - Exact bit-for-bit token mask verification over entire vocab + EOS gating.
//      - Bounded 256-state LRU cache hit-rate, eviction bound, and O(1) latency verification.
//      - `snapshot()` / `restore()` / `clone()` for `TVD=0` speculative verification.
//      - `allow_thinking_prefix("</think>")` mid-token transition + rejection of invalid post-think bytes.
//   4. GPU Token Bitmask Kernel (`kernels/token_mask.cuh`) when compiled with CUDA:
//      - Single-row FP32/FP16 (`V=248,320` & `V=1003`) exact `-INFINITY` masking.
//      - Batched `[T, V]` speculative verify masking with `d_row_active` skip support.
//      - End-to-end FSM -> GPU mask -> constrained greedy decoding producing valid schema JSON.

#include "optc/chat_template.hpp"
#include "optc/http_server.hpp"
#include "optc/json_mini.hpp"
#include "optc/json_schema_fsm.hpp"
#include "optc/model_runner.hpp"
#ifdef __CUDACC__
#include "optc/fsm_gpu_runtime.hpp"
#endif
#include "optc/tokenizer.hpp"

#ifdef __CUDACC__
#include "token_mask.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

#ifdef __CUDACC__
#define CUDA_CK(expr)                                                                         \
    do {                                                                                      \
        cudaError_t _e = (expr);                                                              \
        if (_e != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA ERROR at %s:%d: %s (%s)\n",                            \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_e));                  \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)
#endif

namespace {

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct EnvRestore {
    std::string name;
    bool had_val = false;
    std::string old_val;

    explicit EnvRestore(const char* n) : name(n) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
        const char* cur = std::getenv(n);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
        if (cur) {
            had_val = true;
            old_val = cur;
        }
    }
    ~EnvRestore() {
        set_env_var(name.c_str(), had_val ? old_val.c_str() : "");
    }
};

// Synthetic mock tokenizer with tricky multi-char BPE tokens crossing JSON delimiters & UTF-8 boundaries.
class SyntheticJsonTokenizer final : public ITokenizer {
public:
    SyntheticJsonTokenizer() {
        // 0..255: every raw single byte
        tokens_.resize(256);
        for (int b = 0; b < 256; ++b) {
            tokens_[static_cast<size_t>(b)] = std::string(1, static_cast<char>(b));
        }
        // Multi-byte / multi-char BPE tokens
        const std::vector<std::string> extras = {
            "{\"name\": \"",     // 256: crosses object open + key + colon + string open
            "\", \"age\": ",     // 257: closes string + comma + next key + colon
            "Alice",             // 258
            "Bob",               // 259
            "123",               // 260
            "42}",               // 261: number + object close
            "true",              // 262
            "false",             // 263
            "null",              // 264
            "</think>\n{",       // 265: closes thinking AND starts JSON object in one token!
            "</think>BAD",       // 266: closes thinking AND immediately violates JSON!
            "</think>",          // 267
            "\\u0041",           // 268: unicode escape 'A'
            "\\uD83D",           // 269: high surrogate half
            "\\uDE80",           // 270: low surrogate half (rocket emoji)
            "\xE4\xBD\xA0",      // 271: complete 3-byte CJK char U+4F60
            "\xE4\xBD",          // 272: partial 3-byte CJK prefix
            "\xA0\"",            // 273: completes 3-byte CJK + closes string
            "   ",               // 274: whitespace
            ", \"extra\": 1",    // 275: forbidden when additionalProperties=false
            "\"ok\"}",           // 276
            "red",               // 277
            "green",             // 278
            "blue",              // 279
            "purple",            // 280
            "<|im_end|>",        // 281: EOS special token
            "<|im_start|>",      // 282: non-EOS special token
            ""                   // 283: empty unused vocab slot (must NEVER be allowed!)
        };
        for (const auto& e : extras) tokens_.push_back(e);
        eos_id_ = 281;
        non_eos_special_id_ = 282;
    }

    bool load_from_file(const std::string&) override { return true; }
    std::vector<int32_t> encode(std::string_view text, bool, bool) const override {
        std::vector<int32_t> ids;
        ids.reserve(text.size());
        for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c));
        return ids;
    }
    std::string decode(const std::vector<int32_t>& ids, bool skip_special) const override {
        std::string out;
        for (int32_t id : ids) {
            if (skip_special && is_special_token(id)) continue;
            out += decode_token(id);
        }
        return out;
    }
    std::string decode_token(int32_t id) const override {
        if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) return "";
        return tokens_[static_cast<size_t>(id)];
    }
    std::string decode_stream_piece(int32_t id, std::string& carry) const override {
        return detail::flush_utf8_stream_carry(carry, decode_token(id));
    }
    size_t vocab_size() const override { return tokens_.size(); }
    int32_t token_to_id(const std::string& tok) const override {
        for (size_t i = 0; i < tokens_.size(); ++i) {
            if (tokens_[i] == tok) return static_cast<int32_t>(i);
        }
        return -1;
    }
    bool is_special_token(int32_t id) const override {
        return id == eos_id_ || id == non_eos_special_id_;
    }
    int32_t bos_token_id() const override { return -1; }
    std::vector<int32_t> eos_token_ids() const override { return {eos_id_}; }
    const char* tokenizer_kind() const noexcept override { return "synthetic_json"; }

    int32_t eos_id() const noexcept { return eos_id_; }
    int32_t non_eos_special_id() const noexcept { return non_eos_special_id_; }

private:
    std::vector<std::string> tokens_;
    int32_t eos_id_ = -1;
    int32_t non_eos_special_id_ = -1;
};

// Verify that `compute_allowed_mask` matches brute-force `is_token_allowed(id)` for EVERY single token id!
void verify_mask_matches_oracle(JsonSchemaFsm& fsm, const ITokenizer& tok, const char* ctx) {
    std::vector<uint32_t> mask;
    const size_t cnt = fsm.compute_allowed_mask(tok, mask);
    const size_t vsz = tok.vocab_size();
    CHECK(mask.size() == (vsz + 31u) / 32u);
    size_t oracle_cnt = 0;
    for (size_t id = 0; id < vsz; ++id) {
        const bool got = ((mask[id >> 5] >> (id & 31)) & 1u) != 0u;
        const bool exp = fsm.is_token_allowed(static_cast<int32_t>(id));
        if (got != exp) {
            std::fprintf(stderr,
                "MASK ORACLE MISMATCH [%s] token_id=%zu ('%s'): mask=%d oracle=%d\n",
                ctx, id, json_escape(tok.decode_token(static_cast<int32_t>(id))).c_str(),
                got ? 1 : 0, exp ? 1 : 0);
            std::abort();
        }
        if (exp) ++oracle_cnt;
    }
    CHECK(cnt == oracle_cnt);
}

// ============================================================================
// PART 1: P5 Parallel / Streaming BPE Tokenization Tests & Benchmark
// ============================================================================
void test_p5_parallel_and_streaming_tokenization(const std::string& fixtures_dir) {
    EnvRestore restore_par("OPTC_PARALLEL_TOK");
    EnvRestore restore_thr("OPTC_PARALLEL_TOK_THREADS");

    const std::filesystem::path base = fixtures_dir.empty()
        ? std::filesystem::path("tests/fixtures")
        : std::filesystem::path(fixtures_dir);
    const std::string qwen_path = (base / "mini_tokenizer.json").string();
    const std::string muse_path = (base / "mini_muse_tokenizer.json").string();
    CHECK(std::filesystem::exists(qwen_path));
    CHECK(std::filesystem::exists(muse_path));

    // Build two >= 256 KiB stress corpora:
    //  (A) Multi-language UTF-8 + code + contractions + JSON + special tokens (has newlines -> Fast Path A)
    //  (B) Giant >= 256 KiB single-line minified JSON + UTF-8 (ZERO newlines -> Piece-List Parallel Path B)
    std::string multi_lang_256k;
    multi_lang_256k.reserve(300000);
    for (int i = 0; multi_lang_256k.size() < 270000; ++i) {
        multi_lang_256k +=
            "def compute_layer_" + std::to_string(i) + "(x, weights):\n"
            "    # Don't skip contractions: I've, we're, they'll, it's, wouldn't!\n"
            "    payload = {\"id\": " + std::to_string(i * 137 + 42) +
            ", \"lang\": \"caf\xC3\xA9 \xE4\xBD\xA0\xE5\xA5\xBD \xCE\xB1\xCE\xB2\xCE\xB3 "
            "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 \xF0\x9F\x9A\x80\", \"score\": 3.14159}\n"
            "    return x * 1234567890 +    len(payload)   \n";
        if (i % 40 == 19) {
            multi_lang_256k += "<|im_end|>\n<|im_start|>user\n<|eot|><|start|>assistant\n<s></s>\n";
        }
    }

    std::string minified_json_256k = "{\"records\":[";
    minified_json_256k.reserve(300000);
    for (int i = 0; minified_json_256k.size() < 270000; ++i) {
        if (i > 0) minified_json_256k += ",";
        minified_json_256k +=
            "{\"idx\":" + std::to_string(i) +
            ",\"hash\":\"k" + std::to_string(i * 2654435761u) +
            "\",\"msg\":\"we're testing \xE4\xBD\xA0\xE5\xA5\xBD \xF0\x9F\x9A\x80 9876543210\"}";
    }
    minified_json_256k += "]}";
    CHECK(minified_json_256k.find('\n') == std::string::npos);

    auto verify_tokenizer_family = [&](const char* kind, const std::string& path, bool test_bos) {
        auto tok_serial   = create_tokenizer(kind);
        auto tok_parallel = create_tokenizer(kind);
        CHECK(tok_serial->load_from_file(path));
        CHECK(tok_parallel->load_from_file(path));

        for (const auto& [label, corpus] : std::vector<std::pair<const char*, const std::string*>>{
                 {"multiline_270KB", &multi_lang_256k},
                 {"minified_no_nl_270KB", &minified_json_256k}}) {
            for (bool parse_sp : {true, false}) {
                const bool add_bos = test_bos && parse_sp;

                set_env_var("OPTC_PARALLEL_TOK", "0");
                CHECK(!optc_parallel_tok_enabled());
                const auto serial_ids = tok_serial->encode(*corpus, add_bos, parse_sp);

                set_env_var("OPTC_PARALLEL_TOK", "1");
                CHECK(optc_parallel_tok_enabled());
                const auto parallel_ids = tok_parallel->encode(*corpus, add_bos, parse_sp);

                CHECK(!serial_ids.empty());
                if (serial_ids != parallel_ids) {
                    std::fprintf(stderr,
                        "[FAIL] %s (%s, parse_sp=%d): serial len=%zu vs parallel len=%zu\n",
                        kind, label, parse_sp ? 1 : 0, serial_ids.size(), parallel_ids.size());
                    for (size_t k = 0; k < (std::min)(serial_ids.size(), parallel_ids.size()); ++k) {
                        if (serial_ids[k] != parallel_ids[k]) {
                            std::fprintf(stderr, "  first diff at idx %zu: serial=%d parallel=%d\n",
                                         k, serial_ids[k], parallel_ids[k]);
                            break;
                        }
                    }
                    std::abort();
                }
                if (!add_bos) {
                    CHECK(tok_parallel->decode(parallel_ids, false) == *corpus);
                }

                // Verify encode_streaming() bit-exact concatenation across chunk sizes
                if (parse_sp) {
                    for (size_t chunk_sz : {size_t{256}, size_t{2048}}) {
                        std::vector<int32_t> streamed;
                        streamed.reserve(serial_ids.size());
                        size_t n_chunks = 0;
                        const size_t emitted = tok_parallel->encode_streaming(
                            *corpus,
                            chunk_sz,
                            [&](const std::vector<int32_t>& chunk) -> bool {
                                CHECK(!chunk.empty() && chunk.size() <= chunk_sz);
                                streamed.insert(streamed.end(), chunk.begin(), chunk.end());
                                ++n_chunks;
                                return true;
                            },
                            add_bos,
                            parse_sp);
                        CHECK(emitted == serial_ids.size());
                        CHECK(streamed == serial_ids);
                        CHECK(n_chunks >= 2);
                    }

                    // Verify early cancellation on chunk 2
                    std::vector<int32_t> early;
                    size_t callbacks = 0;
                    const size_t early_emitted = tok_parallel->encode_streaming(
                        *corpus,
                        512,
                        [&](const std::vector<int32_t>& chunk) -> bool {
                            early.insert(early.end(), chunk.begin(), chunk.end());
                            ++callbacks;
                            return callbacks < 2;
                        },
                        add_bos,
                        parse_sp);
                    CHECK(callbacks == 2);
                    CHECK(early_emitted == early.size());
                    CHECK(early.size() == 1024);
                    CHECK(std::equal(early.begin(), early.end(), serial_ids.begin()));
                }
            }
        }
        std::printf("[PASS] P5 %s: 100%% bit-identical parallel + piece-list + streaming parity (>=270 KB)\n", kind);
    };

    verify_tokenizer_family("qwen4_bpe", qwen_path, /*test_bos=*/false);
    verify_tokenizer_family("muse_bpe",  muse_path, /*test_bos=*/true);
    verify_tokenizer_family("tekken",    muse_path, /*test_bos=*/false);

    // Benchmark serial vs parallel speedup on a realistic high-entropy 512 KiB prompt
    // (unique identifiers & numbers per line so BPE merging actually runs instead of 100% cache hit!)
    {
        std::string bench_prompt;
        bench_prompt.reserve(600000);
        std::mt19937 rng(42u);
        static const char kAlpha[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
        for (int line = 0; bench_prompt.size() < 524288; ++line) {
            bench_prompt += "rec_";
            for (int w = 0; w < 12; ++w) {
                const int wlen = 8 + static_cast<int>(rng() % 14u);
                for (int c = 0; c < wlen; ++c) {
                    bench_prompt.push_back(kAlpha[rng() % (sizeof(kAlpha) - 1u)]);
                }
                bench_prompt.push_back((w + 1 == 12) ? '\n' : ' ');
            }
        }

        Qwen4Tokenizer tok_s, tok_p;
        CHECK(tok_s.load_from_file(qwen_path));
        CHECK(tok_p.load_from_file(qwen_path));

        // Warm up once
        set_env_var("OPTC_PARALLEL_TOK", "0");
        const auto ref_ids = tok_s.encode(bench_prompt, false, true);
        set_env_var("OPTC_PARALLEL_TOK", "1");
        const auto par_ids = tok_p.encode(bench_prompt, false, true);
        CHECK(ref_ids == par_ids);

        constexpr int kIters = 5;
        double best_serial_ms = 1e9;
        set_env_var("OPTC_PARALLEL_TOK", "0");
        for (int it = 0; it < kIters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            const auto ids = tok_s.encode(bench_prompt, false, true);
            auto t1 = std::chrono::steady_clock::now();
            CHECK(ids.size() == ref_ids.size());
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ms < best_serial_ms) best_serial_ms = ms;
        }

        double best_parallel_ms = 1e9;
        set_env_var("OPTC_PARALLEL_TOK", "1");
        for (int it = 0; it < kIters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            const auto ids = tok_p.encode(bench_prompt, false, true);
            auto t1 = std::chrono::steady_clock::now();
            CHECK(ids.size() == ref_ids.size());
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ms < best_parallel_ms) best_parallel_ms = ms;
        }

        const double speedup = best_serial_ms / (std::max)(best_parallel_ms, 1e-6);
        std::printf("[BENCH] P5 Parallel BPE mini-vocab (%.1f KiB, %zu toks, %zu threads): serial=%.2f ms | parallel=%.2f ms | speedup=%.2fx\n",
                    bench_prompt.size() / 1024.0, ref_ids.size(), optc_parallel_tok_threads(),
                    best_serial_ms, best_parallel_ms, speedup);
        if (optc_parallel_tok_threads() >= 4) {
            CHECK(speedup > 2.0);
        }

        // Also benchmark realistic rich-BPE tokenizer (all 2-letter + 3-letter ASCII merges, 1 MiB prompt
        // -> ~256K tokens, where BPE merge heap dominates just like 150K-250K production vocabs!)
        std::string rich_json = "{\"version\":\"1.0\",\"added_tokens\":[{\"id\":0,\"content\":\"<|im_end|>\",\"special\":true}],\"model\":{\"type\":\"BPE\",\"vocab\":{";
        rich_json.reserve(512 * 1024);
        int next_id = 1;
        // Single printable ASCII + space(Ġ) + newline(Ċ)
        std::vector<std::string> base_syms;
        for (int c = 33; c <= 126; ++c) {
            std::string ch(1, static_cast<char>(c));
            if (next_id > 1) rich_json += ",";
            rich_json += "\"" + json_escape(ch) + "\":" + std::to_string(next_id++);
        }
        rich_json += ",\"\xC4\xA0\":" + std::to_string(next_id++); // space
        rich_json += ",\"\xC4\x8A\":" + std::to_string(next_id++); // newline
        // Add 26*26 = 676 lowercase bigrams + 26*26*4 = 2704 trigrams -> realistic multi-round BPE merges!
        std::vector<std::string> merge_list;
        merge_list.reserve(3500);
        for (char a = 'a'; a <= 'z'; ++a) {
            for (char b = 'a'; b <= 'z'; ++b) {
                std::string ab;
                ab.push_back(a);
                ab.push_back(b);
                rich_json += ",\"" + ab + "\":" + std::to_string(next_id++);
                merge_list.push_back(std::string(1, a) + " " + std::string(1, b));
            }
        }
        for (char a = 'a'; a <= 'z'; ++a) {
            for (char b = 'a'; b <= 'z'; ++b) {
                for (char c : {'a', 'e', 'i', 'o'}) {
                    std::string ab;
                    ab.push_back(a);
                    ab.push_back(b);
                    std::string abc = ab + c;
                    rich_json += ",\"" + abc + "\":" + std::to_string(next_id++);
                    merge_list.push_back(ab + " " + std::string(1, c));
                }
            }
        }
        rich_json += "},\"merges\":[";
        for (size_t mi = 0; mi < merge_list.size(); ++mi) {
            if (mi > 0) rich_json += ",";
            rich_json += "\"" + merge_list[mi] + "\"";
        }
        rich_json += "]}}";

        const auto rich_tmp = std::filesystem::temp_directory_path() / "phylotic_p5_rich_bpe_bench.json";
        struct RichCleanup {
            std::filesystem::path p;
            ~RichCleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
        } rich_cleanup{rich_tmp};
        {
            std::ofstream wf(rich_tmp, std::ios::binary | std::ios::trunc);
            CHECK(wf.good());
            wf.write(rich_json.data(), static_cast<std::streamsize>(rich_json.size()));
        }

        Qwen4Tokenizer rich_s, rich_p;
        CHECK(rich_s.load_from_file(rich_tmp.string()));
        CHECK(rich_p.load_from_file(rich_tmp.string()));

        // 1 MiB high-entropy lowercase+mixed text (~256K tokens)
        std::string rich_prompt;
        rich_prompt.reserve(1100000);
        std::mt19937 rng2(2026u);
        for (int line = 0; rich_prompt.size() < 1048576; ++line) {
            for (int w = 0; w < 10; ++w) {
                const int wlen = 10 + static_cast<int>(rng2() % 14u);
                for (int c = 0; c < wlen; ++c) {
                    rich_prompt.push_back(static_cast<char>('a' + (rng2() % 26u)));
                }
                rich_prompt.push_back((w + 1 == 10) ? '\n' : ' ');
            }
        }

        set_env_var("OPTC_PARALLEL_TOK", "0");
        const auto rich_ref = rich_s.encode(rich_prompt, false, true);
        set_env_var("OPTC_PARALLEL_TOK", "1");
        const auto rich_par = rich_p.encode(rich_prompt, false, true);
        CHECK(rich_ref == rich_par);
        CHECK(rich_p.decode(rich_par, false) == rich_prompt);

        double rich_serial_ms = 1e9;
        set_env_var("OPTC_PARALLEL_TOK", "0");
        for (int it = 0; it < 3; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            const auto ids = rich_s.encode(rich_prompt, false, true);
            auto t1 = std::chrono::steady_clock::now();
            CHECK(ids.size() == rich_ref.size());
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ms < rich_serial_ms) rich_serial_ms = ms;
        }

        double rich_parallel_ms = 1e9;
        set_env_var("OPTC_PARALLEL_TOK", "1");
        for (int it = 0; it < 3; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            const auto ids = rich_p.encode(rich_prompt, false, true);
            auto t1 = std::chrono::steady_clock::now();
            CHECK(ids.size() == rich_ref.size());
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ms < rich_parallel_ms) rich_parallel_ms = ms;
        }
        const double rich_speedup = rich_serial_ms / (std::max)(rich_parallel_ms, 1e-6);
        std::printf("[BENCH] P5 Parallel BPE rich-merge (%.1f KiB, %zu toks, %zu threads): serial=%.2f ms | parallel=%.2f ms | speedup=%.2fx\n",
                    rich_prompt.size() / 1024.0, rich_ref.size(), optc_parallel_tok_threads(),
                    rich_serial_ms, rich_parallel_ms, rich_speedup);
        if (optc_parallel_tok_threads() >= 8) {
            CHECK(rich_speedup >= 4.0);
        }
    }
}

// ============================================================================
// PART 2: OpenAI `response_format` Parsing & HTTP 400 Validation Tests
// ============================================================================
std::string http_post_raw(int port, const std::string& path, const std::string& body) {
    optc_sock_t cs = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(cs != INVALID_SOCKET);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    CHECK(connect(cs, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    const std::string raw =
        "POST " + path + " HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    size_t sent = 0;
    while (sent < raw.size()) {
        int n = send(cs, raw.data() + sent, static_cast<int>(raw.size() - sent), 0);
        CHECK(n > 0);
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    int n;
    while ((n = recv(cs, buf, sizeof(buf), 0)) > 0) resp.append(buf, n);
    optc_close_sock(cs);
    return resp;
}

void test_response_format_http_parsing() {
    // 1. Omitted -> default Text (0% overhead)
    {
        GenerateRequest req;
        CHECK(OptcHttpServer::parse_request_json_checked(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}]})", "def", req));
        CHECK(req.response_format.kind == ResponseFormatKind::Text);
        CHECK(!req.response_format.active());
    }
    // 2. Explicit {"type": "text"} and null
    {
        GenerateRequest req;
        CHECK(OptcHttpServer::parse_request_json_checked(
            R"({"response_format":{"type":"text"},"messages":[]})", "def", req));
        CHECK(req.response_format.kind == ResponseFormatKind::Text);
        CHECK(!req.response_format.active());

        CHECK(OptcHttpServer::parse_request_json_checked(
            R"({"response_format":null,"messages":[]})", "def", req));
        CHECK(req.response_format.kind == ResponseFormatKind::Text);
    }
    // 3. {"type": "json_object"}
    {
        GenerateRequest req;
        CHECK(OptcHttpServer::parse_request_json_checked(
            R"({"response_format":{"type":"json_object"},"messages":[]})", "def", req));
        CHECK(req.response_format.kind == ResponseFormatKind::JsonObject);
        CHECK(req.response_format.active());
    }
    // 4. {"type": "json_schema", ...}
    {
        GenerateRequest req;
        const std::string body =
            R"({"response_format":{"type":"json_schema","json_schema":{"name":"person","strict":true,"schema":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}}},"messages":[]})";
        CHECK(OptcHttpServer::parse_request_json_checked(body, "def", req));
        CHECK(req.response_format.kind == ResponseFormatKind::JsonSchema);
        CHECK(req.response_format.active());
        CHECK(req.response_format.schema_name == "person");
        CHECK(req.response_format.strict == true);
        JsonVal parsed_schema;
        CHECK(parse_json_root_public(req.response_format.schema_json, parsed_schema));
        CHECK(parsed_schema.kind == JsonVal::JObj);
        CHECK(parsed_schema.get("type")->str == "object");
    }
    // 5. Malformed or uncompilable response_format MUST return false (HTTP 400)
    const std::vector<std::string> bad_payloads = {
        R"({"response_format":"json_object","messages":[]})",
        R"({"response_format":{},"messages":[]})",
        R"({"response_format":{"type":123},"messages":[]})",
        R"({"response_format":{"type":"xml"},"messages":[]})",
        R"({"response_format":{"type":"json_schema"},"messages":[]})",
        R"({"response_format":{"type":"json_schema","json_schema":"bad"},"messages":[]})",
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"x"}},"messages":[]})",
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":"bad"}},"messages":[]})",
        R"({"response_format":{"type":"json_schema","json_schema":{"name":42,"schema":{}}},"messages":[]})",
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{},"strict":"yes"}},"messages":[]})",
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"bad_type","schema":{"type":"bogus"}}},"messages":[]})",
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"bad_ref","schema":{"$ref":"#/$defs/Missing"}}},"messages":[]})",
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"bad_len","schema":{"type":"string","minLength":5,"maxLength":2}}},"messages":[]})"
    };
    for (const auto& bp : bad_payloads) {
        GenerateRequest req;
        CHECK(!OptcHttpServer::parse_request_json_checked(bp, "def", req));
    }

    // 6. Live loopback HTTP server check (fail-closed HTTP 400 when runner doesn't support response_format,
    //    HTTP 400 on bad/uncompilable schema, HTTP 200 once enabled)
    ResponseFormatSpec seen_rf;
    OptcHttpServer srv(
        "D5-Fsm-HttpTest",
        [&](const GenerateRequest& req, TokenCallback cb) -> GenerateStats {
            seen_rf = req.response_format;
            if (cb) cb("{\"ok\":true}");
            GenerateStats st;
            st.prompt_tokens = 4;
            st.completion_tokens = 4;
            return st;
        },
        "test_arch");
    CHECK(srv.bind_and_listen("127.0.0.1", 0));
    const int port = srv.bound_port();
    std::thread thr([&]() { srv.serve_forever(); });

    const std::string valid_rf_body =
        R"({"model":"m","enable_thinking":false,"response_format":{"type":"json_schema","json_schema":{"name":"ok_schema","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}},"messages":[{"role":"user","content":"hi"}]})";

    // Default server has response_format_supported == false -> MUST fail closed with HTTP 400 (no silent 200!)
    const std::string r400_unwired = http_post_raw(port, "/v1/chat/completions", valid_rf_body);
    CHECK(r400_unwired.find("400 Bad Request") != std::string::npos);

    // Enable runner support -> bad schema still 400, valid schema now 200!
    srv.set_response_format_supported(true);

    const std::string r400 = http_post_raw(
        port, "/v1/chat/completions",
        R"({"model":"m","response_format":{"type":"json_schema","json_schema":{"name":"bad","schema":[1,2]}},"messages":[{"role":"user","content":"hi"}]})");
    CHECK(r400.find("400 Bad Request") != std::string::npos);

    const std::string r400_bogus = http_post_raw(
        port, "/v1/chat/completions",
        R"({"model":"m","response_format":{"type":"json_schema","json_schema":{"name":"bad","schema":{"type":"bogus"}}},"messages":[{"role":"user","content":"hi"}]})");
    CHECK(r400_bogus.find("400 Bad Request") != std::string::npos);

    const std::string r200 = http_post_raw(port, "/v1/chat/completions", valid_rf_body);
    CHECK(r200.find("200 OK") != std::string::npos);
    CHECK(seen_rf.kind == ResponseFormatKind::JsonSchema);
    CHECK(seen_rf.schema_name == "ok_schema");

    srv.stop();
    thr.join();
    std::printf("[PASS] OpenAI response_format parsing & HTTP 400/200 validation\n");
}

// ============================================================================
// PART 3: Zero-Dependency `TVD=0` JSON Schema FSM Tests
// ============================================================================
bool fsm_accepts_full(const JsonSchemaFsm& proto, std::string_view json_text) {
    JsonSchemaFsm fsm = proto.clone();
    if (!fsm.advance_bytes(json_text)) return false;
    return fsm.is_accepting();
}

void test_json_schema_fsm_core(const std::string& fixtures_dir) {
    SyntheticJsonTokenizer syn_tok;

    // 1. JsonObject mode: arbitrary valid JSON object only
    {
        std::string err;
        auto fsm = JsonSchemaFsm::for_json_object(&syn_tok, &err);
        CHECK(fsm != nullptr);
        CHECK(fsm_accepts_full(*fsm, "{}"));
        CHECK(fsm_accepts_full(*fsm, "  { \"a\": 1, \"b\": [true, false, null, -3.5e+2, \"hi\\n\\u0041\\uD83D\\uDE80\"] }  "));
        CHECK(!fsm_accepts_full(*fsm, "[1, 2, 3]"));
        CHECK(!fsm_accepts_full(*fsm, "\"hello\""));
        CHECK(!fsm_accepts_full(*fsm, "123"));
        CHECK(!fsm_accepts_full(*fsm, "{"));
        CHECK(!fsm_accepts_full(*fsm, "{\"a\": 1,}"));
        CHECK(!fsm_accepts_full(*fsm, "{\"a\": 01}"));
        CHECK(!fsm_accepts_full(*fsm, "{\"a\": \"\n\"}")); // raw control char forbidden
        CHECK(!fsm_accepts_full(*fsm, "{\"a\": \"\\uD800\"}")); // lone high surrogate
        CHECK(!fsm_accepts_full(*fsm, "{\"a\": \"\\uDC00\"}")); // lone low surrogate
        CHECK(!fsm_accepts_full(*fsm, "{} trailing"));
        std::printf("[PASS] JsonSchemaFsm JsonObject mode + RFC 8259 strict syntax\n");
    }

    // 2. Properties, required, additionalProperties: false, types, nullable, type arrays
    {
        const std::string schema = R"({
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 2, "maxLength": 5},
                "age": {"type": "integer"},
                "score": {"type": "number"},
                "tag": {"type": ["string", "null"]},
                "opt": {"type": "boolean", "nullable": true}
            },
            "required": ["name", "age"],
            "additionalProperties": false
        })";
        std::string err;
        auto fsm = JsonSchemaFsm::from_schema_json(schema, &syn_tok, &err);
        CHECK(fsm != nullptr);

        CHECK(fsm_accepts_full(*fsm, R"({"name":"Al","age":30})"));
        CHECK(fsm_accepts_full(*fsm, R"({"age":0,"name":"Alice","score":-1.25e-3,"tag":null,"opt":true})"));
        CHECK(fsm_accepts_full(*fsm, R"({"name":"\u4F60\u597D","age":-7,"tag":"vip","opt":null})")); // length 2 UTF-16
        CHECK(fsm_accepts_full(*fsm, "{\"name\":\"\xE4\xBD\xA0\xE5\xA5\xBD\",\"age\":1}")); // length 2 UTF-8 CJK!

        // Rejections:
        CHECK(!fsm_accepts_full(*fsm, R"({"name":"Al"})"));                          // missing required 'age'
        CHECK(!fsm_accepts_full(*fsm, R"({"name":"A","age":30})"));                  // minLength=2 violated
        CHECK(!fsm_accepts_full(*fsm, R"({"name":"Alexander","age":30})"));          // maxLength=5 violated
        CHECK(!fsm_accepts_full(*fsm, R"({"name":"Al","age":30.5})"));               // float rejected for integer
        CHECK(!fsm_accepts_full(*fsm, R"({"name":"Al","age":1e2})"));                // exponent rejected for integer
        CHECK(!fsm_accepts_full(*fsm, R"({"name":"Al","age":30,"extra":1})"));       // additionalProperties: false
        CHECK(!fsm_accepts_full(*fsm, R"({"name":"Al","age":30,"age":31})"));        // duplicate property key
        CHECK(!fsm_accepts_full(*fsm, R"({"name":"Al","age":30,"tag":123})"));       // not string|null
        std::printf("[PASS] JsonSchemaFsm properties/required/additionalProperties/minLength/maxLength/nullable\n");
    }

    // 3. Arrays: items, prefixItems, minItems, maxItems
    {
        const std::string schema = R"({
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 3
        })";
        auto fsm = JsonSchemaFsm::from_schema_json(schema, &syn_tok);
        CHECK(fsm != nullptr);
        CHECK(!fsm_accepts_full(*fsm, "[]"));
        CHECK(!fsm_accepts_full(*fsm, "[1]"));
        CHECK(fsm_accepts_full(*fsm, "[1, 2]"));
        CHECK(fsm_accepts_full(*fsm, "[1, -2, 300]"));
        CHECK(!fsm_accepts_full(*fsm, "[1, 2, 3, 4]"));
        CHECK(!fsm_accepts_full(*fsm, "[1, \"two\"]"));
        std::printf("[PASS] JsonSchemaFsm array items/minItems/maxItems\n");
    }

    // 4. enum, const, anyOf, exact oneOf, and recursive $defs / $ref
    {
        const std::string schema = R"({
            "$defs": {
                "Color": {"type": "string", "enum": ["red", "green", "blue"]},
                "Node": {
                    "type": "object",
                    "properties": {
                        "val": {"type": "integer"},
                        "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                    },
                    "required": ["val", "next"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {
                "version": {"const": 2},
                "color": {"$ref": "#/$defs/Color"},
                "mode": {"enum": ["auto", 0, null, true]},
                "list": {"$ref": "#/$defs/Node"},
                "strict_float": {"oneOf": [{"type": "number"}, {"type": "integer"}]}
            },
            "required": ["version", "color", "list"],
            "additionalProperties": false
        })";
        std::string err;
        auto fsm = JsonSchemaFsm::from_schema_json(schema, &syn_tok, &err);
        CHECK(fsm != nullptr);

        CHECK(fsm_accepts_full(*fsm, R"({"version":2,"color":"green","list":{"val":1,"next":{"val":2,"next":null}}})"));
        CHECK(fsm_accepts_full(*fsm, R"({"version":2,"color":"blue","mode":"auto","list":{"val":0,"next":null},"strict_float":5.5})"));
        CHECK(fsm_accepts_full(*fsm, R"({"version":2,"color":"red","mode":0,"list":{"val":-3,"next":null}})"));
        CHECK(fsm_accepts_full(*fsm, R"({"version":2,"color":"red","mode":null,"list":{"val":9,"next":null}})"));

        // Rejections
        CHECK(!fsm_accepts_full(*fsm, R"({"version":3,"color":"red","list":{"val":1,"next":null}})"));      // const=2 violated
        CHECK(!fsm_accepts_full(*fsm, R"({"version":2,"color":"purple","list":{"val":1,"next":null}})"));   // enum violated
        CHECK(!fsm_accepts_full(*fsm, R"({"version":2,"color":"red","mode":false,"list":{"val":1,"next":null}})")); // mode enum excludes false
        CHECK(!fsm_accepts_full(*fsm, R"({"version":2,"color":"red","list":{"val":1,"next":null},"strict_float":5})")); // oneOf: 5 matches BOTH number and integer!
        CHECK(!fsm_accepts_full(*fsm, R"({"version":2,"color":"red","list":{"val":1}})"));                  // recursive required 'next' missing

        // Verify numeric enum deadlock-free prefix pruning: at "version":, digit '9' is IMMEDIATELY rejected!
        {
            JsonSchemaFsm probe = fsm->clone();
            CHECK(probe.advance_bytes(R"({"version":)"));
            CHECK(probe.can_advance_bytes("2"));
            CHECK(!probe.can_advance_bytes("9"));
            CHECK(!probe.can_advance_bytes("-"));
        }
        std::printf("[PASS] JsonSchemaFsm enum/const/anyOf/oneOf/recursive-$defs-$ref\n");
    }

    // 4b. Adversarial review regression suite: chained $ref, cyclic $ref error, nested oneOf,
    //     numeric spelling equivalence (1.0/1e2/1.50), bounds validation, and cache invalidation.
    {
        // Chained $ref alias: A -> B -> integer (must NOT collapse to kTypeAny!)
        std::string err;
        auto chained = JsonSchemaFsm::from_schema_json(
            R"({"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"type":"integer"}},"$ref":"#/$defs/A"})",
            nullptr, &err);
        CHECK(chained != nullptr);
        CHECK(fsm_accepts_full(*chained, "42"));
        CHECK(!fsm_accepts_full(*chained, "\"hello\""));
        CHECK(!fsm_accepts_full(*chained, "3.14"));

        // Unguarded cyclic $ref (A -> A and A -> B -> A) MUST fail compilation!
        err.clear();
        CHECK(JsonSchemaFsm::from_schema_json(
            R"({"$defs":{"A":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})", nullptr, &err) == nullptr);
        err.clear();
        CHECK(JsonSchemaFsm::from_schema_json(
            R"({"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})", nullptr, &err) == nullptr);

        // Nested oneOf inside array: inner exclusivity must reject [5] (matches BOTH integer and number!)
        auto nested_oo = JsonSchemaFsm::from_schema_json(
            R"({"type":"array","items":{"oneOf":[{"oneOf":[{"type":"integer"},{"type":"number"}]},{"type":"string"}]}})",
            nullptr, &err);
        CHECK(nested_oo != nullptr);
        CHECK(fsm_accepts_full(*nested_oo, R"(["ok", 1.5])"));
        CHECK(!fsm_accepts_full(*nested_oo, R"([5])"));

        // Nested oneOf at root: 5 matches both inner branches -> rejected; 1.5 and "x" accepted
        auto nested_oo_root = JsonSchemaFsm::from_schema_json(
            R"({"oneOf":[{"oneOf":[{"type":"integer"},{"type":"number"}]},{"type":"string"}]})",
            nullptr, &err);
        CHECK(nested_oo_root != nullptr);
        CHECK(fsm_accepts_full(*nested_oo_root, "1.5"));
        CHECK(fsm_accepts_full(*nested_oo_root, "\"x\""));
        CHECK(!fsm_accepts_full(*nested_oo_root, "5"));

        // {"type":"integer","const":1.0} and numeric enum spelling equivalence
        auto int_const = JsonSchemaFsm::from_schema_json(R"({"type":"integer","const":1.0})", nullptr, &err);
        CHECK(int_const != nullptr);
        CHECK(fsm_accepts_full(*int_const, "1"));
        CHECK(!fsm_accepts_full(*int_const, "2"));
        CHECK(!fsm_accepts_full(*int_const, "1.0"));

        auto sci_enum = JsonSchemaFsm::from_schema_json(R"({"enum":[1e2, 1.5]})", nullptr, &err);
        CHECK(sci_enum != nullptr);
        CHECK(fsm_accepts_full(*sci_enum, "100"));
        CHECK(fsm_accepts_full(*sci_enum, "1e2"));
        CHECK(fsm_accepts_full(*sci_enum, "100.0"));
        CHECK(fsm_accepts_full(*sci_enum, "1.5"));
        CHECK(fsm_accepts_full(*sci_enum, "1.50"));
        CHECK(fsm_accepts_full(*sci_enum, "1.5e0"));
        CHECK(!fsm_accepts_full(*sci_enum, "101"));
        CHECK(!fsm_accepts_full(*sci_enum, "1.6"));

        // Out-of-range minLength/maxLength rejected cleanly without UB
        CHECK(JsonSchemaFsm::from_schema_json(R"({"type":"string","maxLength":1e20})", nullptr, &err) == nullptr);

        // Cache invalidation on allow_thinking_prefix() change & bind_tokenizer() rebind
        SyntheticJsonTokenizer syn1, syn2;
        auto cfsm = JsonSchemaFsm::from_schema_json(R"({"type":"integer"})", &syn1);
        CHECK(cfsm != nullptr);
        std::vector<uint32_t> m1, m2;
        cfsm->allow_thinking_prefix("</think>");
        CHECK(cfsm->compute_allowed_mask(m1) > 0);
        CHECK(cfsm->cache_size() == 1u);
        cfsm->allow_thinking_prefix("</reason>");
        CHECK(cfsm->cache_size() == 0u);
        cfsm->bind_tokenizer(syn2);
        CHECK(cfsm->compute_allowed_mask(m2) > 0);
        CHECK(cfsm->cache_size() == 1u);

        // Unsatisfiable required `false` property must be rejected at compile time (fail-closed HTTP 400).
        {
            std::string uerr;
            auto unsat = JsonSchemaFsm::from_schema_json(
                R"({"type":"object","properties":{"x":false},"required":["x"]})", nullptr, &uerr);
            CHECK(unsat == nullptr && !uerr.empty());
        }

        // Optional thinking token (Mistral `[THINK]...[/THINK]` path): allows EITHER `[THINK]` -> InThinking -> `[/THINK]` -> JSON
        // OR direct JSON at token 0 without deadlocking! Also verify compute_allowed_mask() bit + LRU key separation + reset().
        auto vidx1 = JsonSchemaFsm::build_vocab_index(syn1);
        auto opt_fsm = JsonSchemaFsm::from_schema_json(R"({"type":"object","properties":{"k":{"type":"integer"}},"required":["k"],"additionalProperties":false})");
        CHECK(opt_fsm != nullptr);
        opt_fsm->bind_vocab_index(syn1, vidx1);
        const int32_t t_open_spec = syn1.non_eos_special_id();
        opt_fsm->allow_optional_thinking_token(t_open_spec, "</think>");
        CHECK(!opt_fsm->in_thinking_prefix());
        CHECK(opt_fsm->is_token_allowed(t_open_spec));
        CHECK(opt_fsm->is_token_allowed(static_cast<int32_t>('{')));
        std::vector<uint32_t> opt_mask0, opt_mask1, opt_mask_reset;
        CHECK(opt_fsm->compute_allowed_mask(opt_mask0) > 0u);
        CHECK((opt_mask0[static_cast<size_t>(t_open_spec) >> 5] & (1u << (t_open_spec & 31))) != 0u);
        // Branch A: skip thinking -> emit whitespace or '{' -> open-think bit MUST clear and NOT collide in LRU cache!
        {
            auto direct = opt_fsm->clone();
            CHECK(direct.advance_token(static_cast<int32_t>(' ')));
            CHECK(direct.compute_allowed_mask(opt_mask1) > 0u);
            CHECK((opt_mask1[static_cast<size_t>(t_open_spec) >> 5] & (1u << (t_open_spec & 31))) == 0u);
            CHECK(!direct.is_token_allowed(t_open_spec));
            CHECK(direct.advance_token(static_cast<int32_t>('{')));
            CHECK(direct.advance_bytes(R"("k":7})"));
            CHECK(direct.is_accepting());
            // reset() restores at_start=true so open-think token is allowed again
            direct.reset();
            CHECK(direct.compute_allowed_mask(opt_mask_reset) > 0u);
            CHECK((opt_mask_reset[static_cast<size_t>(t_open_spec) >> 5] & (1u << (t_open_spec & 31))) != 0u);
        }
        // Branch B: emit optional open-think token at token 0 -> enters InThinking -> closes `</think>` -> enforces JSON!
        {
            auto with_think = opt_fsm->clone();
            CHECK(with_think.advance_token(t_open_spec));
            CHECK(with_think.in_thinking_prefix());
            CHECK(with_think.advance_bytes("reasoning freely... </think>"));
            CHECK(!with_think.in_thinking_prefix());
            CHECK(!with_think.can_advance_bytes("not_json"));
            CHECK(with_think.advance_bytes(R"({"k":9})"));
            CHECK(with_think.is_accepting());
        }
#ifdef __CUDACC__
        // FsmVocabCache + create_configured_fsm + fail-closed FsmGpuMaskBuffer checks
        {
            FsmVocabCache vc;
            ResponseFormatSpec rfs;
            rfs.kind = ResponseFormatKind::JsonSchema;
            rfs.schema_json = R"({"type":"object","properties":{"k":{"type":"integer"}},"required":["k"],"additionalProperties":false})";
            auto f_q4 = create_configured_fsm(rfs, syn1, vc, "qwen4_exp", /*enable_thinking=*/true, /*use_raw_prompt=*/false);
            CHECK(f_q4 != nullptr && f_q4->in_thinking_prefix());
            auto f_raw = create_configured_fsm(rfs, syn1, vc, "qwen4_exp", /*enable_thinking=*/true, /*use_raw_prompt=*/true);
            CHECK(f_raw != nullptr && !f_raw->in_thinking_prefix());
            auto f_fn = create_configured_fsm(rfs, syn1, vc, "flash_next_exl3", /*enable_thinking=*/true, /*use_raw_prompt=*/false);
            CHECK(f_fn != nullptr && f_fn->in_thinking_prefix());
            auto f_dh = create_configured_fsm(rfs, syn1, vc, "dense_hybrid", /*enable_thinking=*/false, /*use_raw_prompt=*/false);
            CHECK(f_dh != nullptr && !f_dh->in_thinking_prefix());

            // Fail-closed check: dead FSM must throw instead of silently returning nullptr (unmasked TVD>0).
            CHECK(!f_raw->advance_bytes("NOT_JSON"));
            CHECK(f_raw->is_dead());
            FsmGpuMaskBuffer buf;
            bool threw_dead = false;
            try {
                (void)buf.upload_single(*f_raw, syn1.vocab_size(), nullptr);
            } catch (const std::runtime_error&) {
                threw_dead = true;
            }
            CHECK(threw_dead);
        }
#endif
        std::printf("[PASS] JsonSchemaFsm chained-$ref/cycle/nested-oneOf/num-spelling/cache-invalidation/opt-think/fail-closed\n");
    }

    // 5. Exact Token-Mask Oracle Verification + LRU Cache O(1) Hit + Speculative TVD=0 Snapshot/Restore
    {
        const std::string schema = R"({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"}
            },
            "required": ["name", "age"],
            "additionalProperties": false
        })";
        auto fsm = JsonSchemaFsm::from_schema_json(schema, &syn_tok);
        CHECK(fsm != nullptr);

        // Multi-char cross-boundary token trajectory: {"name": " -> Alice -> ", "age":  -> 42} -> EOS
        const int32_t t_open_name = syn_tok.token_to_id("{\"name\": \"");
        const int32_t t_alice     = syn_tok.token_to_id("Alice");
        const int32_t t_mid_age   = syn_tok.token_to_id("\", \"age\": ");
        const int32_t t_42_close  = syn_tok.token_to_id("42}");
        const int32_t t_extra     = syn_tok.token_to_id(", \"extra\": 1");
        const int32_t t_eos       = syn_tok.eos_id();
        const int32_t t_spec      = syn_tok.non_eos_special_id();
        const int32_t t_empty     = static_cast<int32_t>(syn_tok.vocab_size() - 1);
        CHECK(t_open_name >= 0 && t_alice >= 0 && t_mid_age >= 0 && t_42_close >= 0);

        verify_mask_matches_oracle(*fsm, syn_tok, "init");
        CHECK(!fsm->is_token_allowed(t_eos));
        CHECK(!fsm->is_token_allowed(t_spec));
        CHECK(!fsm->is_token_allowed(t_empty));
        CHECK(fsm->is_token_allowed(t_open_name));
        CHECK(fsm->advance_token(t_open_name));

        verify_mask_matches_oracle(*fsm, syn_tok, "in_name_string");
        CHECK(!fsm->is_token_allowed(t_eos));
        CHECK(fsm->is_token_allowed(t_alice));

        // Verify O(1) LRU cache hit on repeated unconstrained string states!
        const size_t misses_before = fsm->cache_misses();
        CHECK(fsm->advance_token(t_alice));
        std::vector<uint32_t> mask_after_alice;
        CHECK(fsm->compute_allowed_mask(mask_after_alice) > 0);
        // Same canonical unconstrained InString state -> MUST be a cache hit!
        CHECK(fsm->cache_misses() == misses_before);
        CHECK(fsm->cache_hits() >= 1);

        // Verify TVD=0 speculative verification: snapshot -> draft [mid_age, 42}, extra(BAD)] -> restore -> commit
        const JsonFsmSnapshot snap = fsm->snapshot();
        JsonSchemaFsm reference = fsm->clone();

        std::vector<uint32_t> m0, m1, m2;
        CHECK(fsm->compute_allowed_mask(m0) > 0);
        CHECK(((m0[t_mid_age >> 5] >> (t_mid_age & 31)) & 1u) == 1u);
        CHECK(fsm->advance_token(t_mid_age));
        verify_mask_matches_oracle(*fsm, syn_tok, "spec_step1");

        CHECK(fsm->compute_allowed_mask(m1) > 0);
        CHECK(((m1[t_42_close >> 5] >> (t_42_close & 31)) & 1u) == 1u);
        CHECK(fsm->advance_token(t_42_close));
        verify_mask_matches_oracle(*fsm, syn_tok, "spec_step2_done");

        // Now in Done state: EOS is ALLOWED, while `, "extra": 1` is FORBIDDEN (bit == 0 -> TVD=0 reject!)
        CHECK(fsm->compute_allowed_mask(m2) > 0);
        CHECK(((m2[t_eos >> 5] >> (t_eos & 31)) & 1u) == 1u);
        CHECK(((m2[t_extra >> 5] >> (t_extra & 31)) & 1u) == 0u);
        CHECK(!fsm->advance_token(t_extra));
        CHECK(fsm->is_dead());

        // Restore to pre-spec snapshot and commit accepted prefix [t_mid_age, t_42_close] + EOS!
        fsm->restore(snap);
        CHECK(!fsm->is_dead());
        CHECK(fsm->state_key() == reference.state_key());
        CHECK(fsm->advance_token(t_mid_age));
        CHECK(fsm->advance_token(t_42_close));
        CHECK(fsm->is_accepting());
        CHECK(fsm->advance_token(t_eos));
        CHECK(fsm->is_finished());

        std::printf("[PASS] JsonSchemaFsm exact mask oracle + O(1) LRU cache + TVD=0 spec snapshot/restore\n");
    }

    // 6. allow_thinking_prefix("</think>") verification (including mid-token transition!)
    {
        const std::string schema = R"({"type":"object","properties":{"ans":{"type":"integer"}},"required":["ans"],"additionalProperties":false})";
        auto fsm = JsonSchemaFsm::from_schema_json(schema, &syn_tok);
        CHECK(fsm != nullptr);
        fsm->allow_thinking_prefix("</think>");
        CHECK(fsm->in_thinking_prefix());
        CHECK(!fsm->is_accepting());

        const int32_t t_eos         = syn_tok.eos_id();
        const int32_t t_close_open  = syn_tok.token_to_id("</think>\n{");
        const int32_t t_close_bad   = syn_tok.token_to_id("</think>BAD");
        CHECK(t_close_open >= 0 && t_close_bad >= 0);

        verify_mask_matches_oracle(*fsm, syn_tok, "in_thinking");
        CHECK(!fsm->is_token_allowed(t_eos));          // EOS forbidden during thinking
        CHECK(fsm->is_token_allowed(t_close_open));    // "</think>\n{" is valid!
        CHECK(!fsm->is_token_allowed(t_close_bad));    // "</think>BAD" fails JSON root!

        // Arbitrary non-JSON reasoning text allowed before </think>
        CHECK(fsm->advance_bytes("<think>\nLet's compute 2+2 = 4. [not valid json at all!]\n"));
        CHECK(fsm->in_thinking_prefix());
        CHECK(!fsm->is_accepting());

        // Mid-token transition out of thinking directly into `{`!
        CHECK(fsm->advance_token(t_close_open));
        CHECK(!fsm->in_thinking_prefix());
        CHECK(fsm->advance_bytes("\"ans\": 4}"));
        CHECK(fsm->is_accepting());
        CHECK(fsm->is_token_allowed(t_eos));
        std::printf("[PASS] JsonSchemaFsm allow_thinking_prefix(\"</think>\") mid-token transition\n");
    }

    // 7. Real Qwen4 mini_tokenizer.json oracle + cache-hit microbenchmark (< 1 us) + 256-entry LRU bound
    {
        const std::filesystem::path base = fixtures_dir.empty()
            ? std::filesystem::path("tests/fixtures")
            : std::filesystem::path(fixtures_dir);
        Qwen4Tokenizer qtok;
        CHECK(qtok.load_from_file((base / "mini_tokenizer.json").string()));

        const std::string schema = R"({
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "items": {"type": "array", "items": {"type": "integer"}}
            },
            "required": ["summary", "items"],
            "additionalProperties": false
        })";
        auto fsm = JsonSchemaFsm::from_schema_json(schema, &qtok);
        CHECK(fsm != nullptr);

        const std::string valid_doc = R"({"summary": "Hello world from Qwen4!", "items": [1, 2, 3, 42]})";
        const auto doc_ids = qtok.encode(valid_doc, false, true);
        CHECK(!doc_ids.empty());
        for (size_t i = 0; i < doc_ids.size(); ++i) {
            verify_mask_matches_oracle(*fsm, qtok, "qwen4_doc_step");
            CHECK(fsm->advance_token(doc_ids[i]));
        }
        CHECK(fsm->is_accepting());
        verify_mask_matches_oracle(*fsm, qtok, "qwen4_doc_end");
        for (int32_t eid : qtok.eos_token_ids()) {
            CHECK(fsm->is_token_allowed(eid));
        }

        // Benchmark O(1) cache hit latency over 10,000 repeated calls
        std::vector<uint32_t> mask_buf;
        (void)fsm->compute_allowed_mask(mask_buf); // ensure hot
        const size_t h0 = fsm->cache_hits();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10000; ++i) {
            (void)fsm->compute_allowed_mask(mask_buf);
        }
        auto t1 = std::chrono::steady_clock::now();
        CHECK(fsm->cache_hits() == h0 + 10000u);
        const double us_per_hit = std::chrono::duration<double, std::micro>(t1 - t0).count() / 10000.0;
        std::printf("[BENCH] JsonSchemaFsm LRU cache hit (V=%zu): %.3f us/call (hits=%zu, misses=%zu)\n",
                    qtok.vocab_size(), us_per_hit, fsm->cache_hits(), fsm->cache_misses());

        // Verify LRU capacity stays bounded at <= 256 even after > 300 distinct states
        const std::string bounded_schema = R"({"type":"string","maxLength":400})";
        auto bfsm = JsonSchemaFsm::from_schema_json(bounded_schema, &qtok);
        CHECK(bfsm != nullptr);
        CHECK(bfsm->advance_bytes("\""));
        for (int i = 0; i < 320; ++i) {
            (void)bfsm->compute_allowed_mask(mask_buf);
            CHECK(bfsm->advance_bytes("a"));
        }
        CHECK(bfsm->cache_size() <= 256u);
        std::printf("[PASS] JsonSchemaFsm Qwen4 real-token oracle + bounded LRU (size=%zu <= 256)\n",
                    bfsm->cache_size());
    }
}

// ============================================================================
// PART 4: GPU Token Bitmask Kernel Tests (`kernels/token_mask.cuh`)
// ============================================================================
#ifdef __CUDACC__
void test_gpu_token_mask_kernels() {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        std::printf("[SKIP] No CUDA device available for GPU token_mask kernel test\n");
        return;
    }

    // 1. Single-row FP32 & FP16 at V=248,320 and odd V=1003
    for (int V : {1003, 248320}) {
        const size_t n_words = static_cast<size_t>((V + 31) / 32);
        std::vector<float> h_logits(static_cast<size_t>(V));
        std::vector<float> h_ref(static_cast<size_t>(V));
        std::vector<uint32_t> h_mask(n_words, 0u);
        std::mt19937 rng(static_cast<uint32_t>(V) ^ 0x5A5A1234u);
        for (int i = 0; i < V; ++i) {
            const float val = static_cast<float>((i % 97) - 48) * 0.25f;
            h_logits[static_cast<size_t>(i)] = val;
            const bool allow = (rng() & 3u) == 0u;
            if (allow) {
                h_mask[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
                h_ref[static_cast<size_t>(i)] = val;
            } else {
                h_ref[static_cast<size_t>(i)] = -std::numeric_limits<float>::infinity();
            }
        }

        float* d_logits = nullptr;
        uint32_t* d_mask = nullptr;
        CUDA_CK(cudaMalloc(&d_logits, static_cast<size_t>(V) * sizeof(float)));
        CUDA_CK(cudaMalloc(&d_mask, n_words * sizeof(uint32_t)));
        CUDA_CK(cudaMemcpy(d_logits, h_logits.data(), static_cast<size_t>(V) * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CK(cudaMemcpy(d_mask, h_mask.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice));

        optc::kernels::launch_apply_token_bitmask(d_logits, d_mask, V);
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaDeviceSynchronize());

        std::vector<float> h_out(static_cast<size_t>(V));
        CUDA_CK(cudaMemcpy(h_out.data(), d_logits, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));

        for (int i = 0; i < V; ++i) {
            if (std::isinf(h_ref[static_cast<size_t>(i)])) {
                CHECK(std::isinf(h_out[static_cast<size_t>(i)]) && h_out[static_cast<size_t>(i)] < 0.0f);
            } else {
                CHECK(h_out[static_cast<size_t>(i)] == h_ref[static_cast<size_t>(i)]);
            }
        }

        // FP16 overload check
        std::vector<__half> h_fp16(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) h_fp16[static_cast<size_t>(i)] = __float2half(h_logits[static_cast<size_t>(i)]);
        __half* d_fp16 = nullptr;
        CUDA_CK(cudaMalloc(&d_fp16, static_cast<size_t>(V) * sizeof(__half)));
        CUDA_CK(cudaMemcpy(d_fp16, h_fp16.data(), static_cast<size_t>(V) * sizeof(__half), cudaMemcpyHostToDevice));
        optc::kernels::launch_apply_token_bitmask(d_fp16, d_mask, V);
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaDeviceSynchronize());
        std::vector<__half> h_fp16_out(static_cast<size_t>(V));
        CUDA_CK(cudaMemcpy(h_fp16_out.data(), d_fp16, static_cast<size_t>(V) * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int i = 0; i < V; ++i) {
            const float v = __half2float(h_fp16_out[static_cast<size_t>(i)]);
            if (std::isinf(h_ref[static_cast<size_t>(i)])) {
                CHECK(std::isinf(v) && v < 0.0f);
            } else {
                CHECK(v == __half2float(h_fp16[static_cast<size_t>(i)]));
            }
        }

        CUDA_CK(cudaFree(d_fp16));
        CUDA_CK(cudaFree(d_logits));
        CUDA_CK(cudaFree(d_mask));
    }

    // 2. Batched [T=8, V=248,320] speculative verify overload with non-packed stride & `d_row_active`
    {
        constexpr int T = 8;
        constexpr int V = 248320;
        constexpr size_t kLogitStride = 248384; // padded stride
        constexpr size_t kMaskStride  = (V + 31) / 32 + 4;
        std::vector<float> h_logits(static_cast<size_t>(T) * kLogitStride, 1.5f);
        std::vector<uint32_t> h_masks(static_cast<size_t>(T) * kMaskStride, 0u);
        std::vector<uint8_t> h_active = {1, 0, 1, 1, 0, 1, 1, 1};

        for (int r = 0; r < T; ++r) {
            for (int i = 0; i < V; ++i) {
                h_logits[static_cast<size_t>(r) * kLogitStride + static_cast<size_t>(i)] =
                    static_cast<float>((r + 1) * 10 + (i % 13));
                if (((i + r) % 7) == 0) {
                    h_masks[static_cast<size_t>(r) * kMaskStride + static_cast<size_t>(i >> 5)] |=
                        (1u << (i & 31));
                }
            }
        }

        float* d_logits = nullptr;
        uint32_t* d_masks = nullptr;
        uint8_t* d_active = nullptr;
        CUDA_CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CUDA_CK(cudaMalloc(&d_masks, h_masks.size() * sizeof(uint32_t)));
        CUDA_CK(cudaMalloc(&d_active, h_active.size() * sizeof(uint8_t)));
        CUDA_CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CK(cudaMemcpy(d_masks, h_masks.data(), h_masks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CK(cudaMemcpy(d_active, h_active.data(), h_active.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));

        optc::kernels::launch_apply_token_bitmask_batch(
            d_logits, d_masks, T, V, kLogitStride, kMaskStride, d_active);
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaDeviceSynchronize());

        std::vector<float> h_out(h_logits.size());
        CUDA_CK(cudaMemcpy(h_out.data(), d_logits, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int r = 0; r < T; ++r) {
            for (int i = 0; i < V; ++i) {
                const size_t idx = static_cast<size_t>(r) * kLogitStride + static_cast<size_t>(i);
                const float orig = h_logits[idx];
                const float got  = h_out[idx];
                if (h_active[static_cast<size_t>(r)] == 0u) {
                    CHECK(got == orig); // inactive row 100% untouched!
                } else if (((i + r) % 7) == 0) {
                    CHECK(got == orig);
                } else {
                    CHECK(std::isinf(got) && got < 0.0f);
                }
            }
        }

        CUDA_CK(cudaFree(d_active));
        CUDA_CK(cudaFree(d_masks));
        CUDA_CK(cudaFree(d_logits));
    }

    // 3. End-to-end FSM + GPU bitmask constrained greedy decoding loop (adversarial random logits -> 100% valid schema JSON!)
    {
        SyntheticJsonTokenizer syn_tok;
        const std::string schema = R"({
            "type": "object",
            "properties": {
                "color": {"type": "string", "enum": ["red", "green", "blue"]},
                "count": {"type": "integer", "enum": [1, 2, 3]}
            },
            "required": ["color", "count"],
            "additionalProperties": false
        })";
        auto fsm = JsonSchemaFsm::from_schema_json(schema, &syn_tok);
        CHECK(fsm != nullptr);

        const int V = static_cast<int>(syn_tok.vocab_size());
        const size_t n_words = static_cast<size_t>((V + 31) / 32);
        float* d_logits = nullptr;
        uint32_t* d_mask = nullptr;
        CUDA_CK(cudaMalloc(&d_logits, static_cast<size_t>(V) * sizeof(float)));
        CUDA_CK(cudaMalloc(&d_mask, n_words * sizeof(uint32_t)));

        std::mt19937 rng(98765u);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        std::vector<float> h_logits(static_cast<size_t>(V));
        std::vector<uint32_t> h_mask;
        std::string generated;

        for (int step = 0; step < 64 && !fsm->is_finished(); ++step) {
            const size_t allowed = fsm->compute_allowed_mask(h_mask);
            CHECK(allowed > 0);
            for (int i = 0; i < V; ++i) h_logits[static_cast<size_t>(i)] = dist(rng);
            // Bias slightly toward non-whitespace / closing tokens so greedy finishes briskly
            h_logits[static_cast<size_t>(syn_tok.eos_id())] = 8.0f;
            for (int c = 'a'; c <= 'z'; ++c) h_logits[static_cast<size_t>(c)] += 2.0f;
            h_logits[static_cast<size_t>('{')] += 4.0f;
            h_logits[static_cast<size_t>('}')] += 6.0f;
            h_logits[static_cast<size_t>('"')] += 4.0f;
            h_logits[static_cast<size_t>(':')] += 4.0f;
            h_logits[static_cast<size_t>(',')] += 4.0f;
            h_logits[static_cast<size_t>('1')] += 4.0f;
            h_logits[static_cast<size_t>('2')] += 4.0f;
            h_logits[static_cast<size_t>('3')] += 4.0f;

            CUDA_CK(cudaMemcpy(d_logits, h_logits.data(), static_cast<size_t>(V) * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CK(cudaMemcpy(d_mask, h_mask.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
            optc::kernels::launch_apply_token_bitmask(d_logits, d_mask, V);
            CUDA_CK(cudaGetLastError());
            CUDA_CK(cudaDeviceSynchronize());
            CUDA_CK(cudaMemcpy(h_logits.data(), d_logits, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));

            int32_t best_id = -1;
            float best_val = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < V; ++i) {
                if (h_logits[static_cast<size_t>(i)] > best_val) {
                    best_val = h_logits[static_cast<size_t>(i)];
                    best_id = static_cast<int32_t>(i);
                }
            }
            CHECK(best_id >= 0 && std::isfinite(best_val));
            CHECK(fsm->advance_token(best_id));
            if (best_id != syn_tok.eos_id()) {
                generated += syn_tok.decode_token(best_id);
            }
        }
        CHECK(fsm->is_finished());

        // Validate generated output with strict RFC 8259 parser AND schema semantics!
        JsonVal parsed;
        CHECK(parse_json_root_public(generated, parsed));
        CHECK(parsed.kind == JsonVal::JObj && parsed.obj.size() == 2u);
        const JsonVal* col = parsed.get("color");
        const JsonVal* cnt = parsed.get("count");
        CHECK(col && col->kind == JsonVal::JStr &&
              (col->str == "red" || col->str == "green" || col->str == "blue"));
        CHECK(cnt && cnt->kind == JsonVal::JNum &&
              (cnt->num == 1.0 || cnt->num == 2.0 || cnt->num == 3.0));

        CUDA_CK(cudaFree(d_logits));
        CUDA_CK(cudaFree(d_mask));
        std::printf("[PASS] GPU token_mask.cuh (FP32/FP16 single + batched [T=8, V=248320] + E2E constrained JSON: %s)\n",
                    generated.c_str());
    }
}
#endif

} // namespace

int main(int argc, char** argv) {
    std::string fixtures_dir = "tests/fixtures";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--fixtures-dir" && i + 1 < argc) {
            fixtures_dir = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--fixtures-dir <dir>]\n", argv[0]);
            return 2;
        }
    }

    test_p5_parallel_and_streaming_tokenization(fixtures_dir);
    test_response_format_http_parsing();
    test_json_schema_fsm_core(fixtures_dir);
#ifdef __CUDACC__
    test_gpu_token_mask_kernels();
#endif

    std::printf("[PASS] ALL test_d5_p5_tok_and_json_fsm checks PASSED!\n");
    return 0;
}
