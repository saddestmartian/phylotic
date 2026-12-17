// Verifies 100% token-for-token parity of Pure C++20 `Qwen4Tokenizer` against official HuggingFace Rust `tokenizers`
// on REAL `Qwen/Qwen4-35B-A3B` `tokenizer-compat/tokenizer.json` (248,077 tokens, 247,587 merges)!

#include "optc/tokenizer.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static std::string parse_str(const std::string& s, size_t& i) {
    ++i;
    std::string out;
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return out;
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else if (e == '"') out.push_back('"');
            else if (e == '\\') out.push_back('\\');
            else out.push_back(e);
        } else out.push_back(c);
    }
    return out;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    optc::Qwen4Tokenizer tok;
    tok.load_from_json("tokenizer.json");
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("[TOK LOAD] Loaded Qwen4-35B tokenizer.json (vocab=%zu) in %.1f ms (pure C++20, zero deps!)\n",
           tok.vocab_size(), load_ms);

    // Read reference fixture produced by Rust `tokenizers`
    std::ifstream rf("./engines/optc-engine-build/qwen4_tok_ref.json", std::ios::binary);
    std::string ref_s((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());

    size_t pos = 0;
    int idx = 0, passed = 0;
    while ((pos = ref_s.find("\"text\"", pos)) != std::string::npos) {
        size_t q = ref_s.find('"', pos + 6);
        std::string text = parse_str(ref_s, q);
        size_t idp = ref_s.find("\"ids\"", q);
        size_t lb = ref_s.find('[', idp) + 1;
        size_t rb = ref_s.find(']', lb);
        std::vector<int32_t> ref_ids;
        for (size_t k = lb; k < rb; ) {
            while (k < rb && (ref_s[k] < '0' || ref_s[k] > '9')) ++k;
            if (k >= rb) break;
            int32_t v = 0;
            while (k < rb && ref_s[k] >= '0' && ref_s[k] <= '9') v = v * 10 + (ref_s[k++] - '0');
            ref_ids.push_back(v);
        }

        auto got = tok.encode(text);
        auto dec = tok.decode(got, false);
        bool ids_ok = (got == ref_ids);
        bool dec_ok = (dec == text);
        printf("  [Prompt %d] len=%zu/%zu ids=%s | roundtrip_decode=%s\n",
               idx, got.size(), ref_ids.size(), ids_ok ? "EXACT" : "DIFF", dec_ok ? "EXACT" : "DIFF");
        if (!ids_ok) {
            printf("    REF: "); for (auto x : ref_ids) printf("%d ", x); printf("\n");
            printf("    GOT: "); for (auto x : got) printf("%d ", x); printf("\n");
        } else {
            ++passed;
        }
        ++idx;
        pos = rb;
    }

    // Throughput benchmark: encode 100 KB of code!
    std::string big;
    for (int i = 0; i < 1200; ++i)
        big += "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n";
    auto b0 = std::chrono::steady_clock::now();
    auto big_ids = tok.encode(big);
    auto b1 = std::chrono::steady_clock::now();
    double enc_ms = std::chrono::duration<double, std::milli>(b1 - b0).count();
    printf("[BENCH] Encoded %.1f KB -> %zu tokens in %.2f ms (%.2f M tok/s pure C++20!)\n",
           big.size() / 1024.0, big_ids.size(), enc_ms, (big_ids.size() / (enc_ms * 1e-3)) / 1e6);

    if (passed != idx) {
        fprintf(stderr, "FAIL: %d/%d prompts matched exact Rust tokenizers!\n", passed, idx);
        return 1;
    }
    printf("[PASS] Pure C++20 Qwen4Tokenizer: %d/%d prompts 100%% TOKEN-FOR-TOKEN IDENTICAL to Rust tokenizers!\n", passed, idx);
    return 0;
}
