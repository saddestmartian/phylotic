// Track D3b (`A7-v2`) Phase 4 — Qwen4-35B-A3B DeepSelect v2 + StrideKV (s=2) + Row-Major `layer_prefill` Verification
//
// Suites:
//   Suite 1: DeepSelect v2 (`L-3` async prefetch + `0.5` rotated-Q lerp + `price[q]` + `score_resident_i8`)
//            across ALL 3 codecs (`K8V8_4TOK_H2`, `K4V4_4TOK_H2`, `DEFECT544_4TOK_H2`) on an 8-layer (`n_qsa=2`)
//            synthetic Qwen4 model with forced CLOCK evictions, verifying 10x `decode_graphs[1]` determinism
//            (`diff_bits == 0`) and `decode_graph_while` (`run_decode_chain_t1`) exact token parity.
//   Suite 2: Batch-Synchronized `StrideKV (s=2)` inside CUDA Graphs:
//            (2A) Cold-KV v2 (`decode_graphs[1]` + `decode_graph_while`), verifying `d_stride_step_` progression,
//                 zero PCIe/UVA xfers (`d_ds_xfer_counts == {0,0,0}`) & zero CLOCK/price mutations on odd steps,
//                 unconditional KV write + `k_I` compression + `cur_blk` inclusion, and 10x graph replay `diff_bits == 0`.
//            (2B) VRAM-resident `K8V8` (`decode_graphs[1]` + `decode_graph_while`) with 10x graph replay `diff_bits == 0`.
//            (2C) VRAM-resident Batched `c=4` (`batch_decode_graphs_`) with `d_batch_stride_step_` progression.
//   Suite 3: Row-Major Layer-Grouped Prefill (`layer_prefill`) exact parity vs 1-pass prefill + `0` prefill readbacks
//            across ALL 3 codecs (`K8V8`, `K4V4`, `DEFECT-544`), plus VRAM-resident `K8V8` exact parity & post-prefill decode.
//   Suite 4: Zero regression on v1 `--cold-kv` (`cold_kv_prefetch == false && kv_retrieve_stride == 1`):
//            0 B extra D3b scratch & 0-bit exact parity vs VRAM-resident `K8V8`.

#include "optc/engine.hpp"
#include "optc/paged_kv_pool.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace optc;

namespace {

#define CHECK_TRUE(cond, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);           \
            std::fprintf(stderr, __VA_ARGS__);                                    \
            std::fprintf(stderr, "\n");                                           \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

#define CK(expr)                                                                  \
    do {                                                                          \
        cudaError_t _e = (expr);                                                  \
        if (_e != cudaSuccess) {                                                  \
            std::fprintf(stderr, "[FAIL] CUDA %s:%d (%s): %s\n",                  \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_e));      \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

// Clone the 4-layer `qwen4_mini_m8.jane` fixture (`GDN,GDN,GDN,QSA`) into an 8-layer (`n_qsa=2`)
// `.jane` container so BOTH `L-3` prefetch across multiple QSA layers (`l=0->3`, `l=4->7`) AND
// multi-pass Row-Major `layer_prefill` (`width = 1 < 2 -> 2 passes`) are exercised on real weights!
static std::string clone_mini_jane_to_8l(const std::string& src_path, const std::string& dst_path) {
    OptcReader rd(src_path);
    const std::string meta_in = rd.metadata_json();

    // Update metadata JSON fields: n_layers: 4 -> 8, layer_types & layer_top_k doubled (compact or spaced JSON)
    auto replace_any = [](std::string& s, const std::string& from1, const std::string& from2, const std::string& to) {
        size_t pos = s.find(from1);
        size_t len = from1.size();
        if (pos == std::string::npos) {
            pos = s.find(from2);
            len = from2.size();
        }
        CHECK_TRUE(pos != std::string::npos, "metadata JSON missing expected field: %s (or %s)", from1.c_str(), from2.c_str());
        s.replace(pos, len, to);
    };
    std::string meta_out = meta_in;
    replace_any(meta_out, "\"n_layers\":4", "\"n_layers\": 4", "\"n_layers\":8");
    replace_any(
        meta_out,
        "\"layer_types\":[\"GDN\",\"GDN\",\"GDN\",\"QSA\"]",
        "\"layer_types\": [\"GDN\", \"GDN\", \"GDN\", \"QSA\"]",
        "\"layer_types\":[\"GDN\",\"GDN\",\"GDN\",\"QSA\",\"GDN\",\"GDN\",\"GDN\",\"QSA\"]");
    replace_any(
        meta_out,
        "\"layer_top_k\":[6,6,4,4]",
        "\"layer_top_k\": [6, 6, 4, 4]",
        "\"layer_top_k\":[6,6,4,4,6,6,4,4]");

    struct OutTensor {
        OptcTensorEntry entry;
        std::vector<uint8_t> data;
    };
    std::vector<OutTensor> out_tensors;
    out_tensors.reserve(rd.entries().size() * 2);

    std::ifstream fin(src_path, std::ios::binary);
    CHECK_TRUE(fin.good(), "failed to open source fixture: %s", src_path.c_str());

    for (const auto& e : rd.entries()) {
        std::vector<uint8_t> buf(static_cast<size_t>(e.nbytes));
        if (e.nbytes > 0) {
            fin.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
            fin.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(e.nbytes));
            CHECK_TRUE(fin.good(), "failed reading tensor %s", e.name);
        }
        OutTensor orig{};
        orig.entry = e;
        orig.data  = buf;
        out_tensors.push_back(std::move(orig));

        // Duplicate `layers.0..3.*` -> `layers.4..7.*`
        const std::string name(e.name);
        if (name.rfind("layers.", 0) == 0 && name.size() > 8 && name[8] == '.' && name[7] >= '0' && name[7] <= '3') {
            std::string dup_name = name;
            dup_name[7] = static_cast<char>(name[7] + 4);
            OutTensor dup{};
            dup.entry = e;
            std::memset(dup.entry.name, 0, sizeof(dup.entry.name));
            std::memcpy(dup.entry.name, dup_name.data(), std::min(dup_name.size(), sizeof(dup.entry.name) - 1));
            dup.data = std::move(buf);
            dup.entry.fnv1a_64 = fnv1a_64(dup.data.data(), dup.data.size());
            out_tensors.push_back(std::move(dup));
        }
    }

    const uint32_t tensor_count = static_cast<uint32_t>(out_tensors.size());
    const uint64_t dir_off      = align_up(sizeof(OptcFileHeader), kOptcAlign);
    const uint64_t dir_bytes    = static_cast<uint64_t>(tensor_count) * sizeof(OptcTensorEntry);
    const uint64_t meta_off     = align_up(dir_off + dir_bytes, kOptcAlign);
    const uint64_t meta_bytes   = static_cast<uint64_t>(meta_out.size());
    uint64_t cur_off            = align_up(meta_off + meta_bytes, kOptcAlign);
    const uint64_t data_off     = cur_off;

    for (auto& t : out_tensors) {
        t.entry.data_offset = cur_off;
        t.entry.nbytes      = static_cast<uint64_t>(t.data.size());
        cur_off             = align_up(cur_off + t.entry.nbytes, kOptcAlign);
    }

    OptcFileHeader hdr{};
    std::memcpy(hdr.magic, kJaneMagic, 8);
    hdr.version              = 1;
    hdr.tensor_count         = tensor_count;
    hdr.directory_offset     = dir_off;
    hdr.data_offset          = data_off;
    hdr.metadata_json_offset = meta_off;
    hdr.metadata_json_bytes  = meta_bytes;
    hdr.total_file_bytes     = cur_off;

    std::filesystem::create_directories(std::filesystem::path(dst_path).parent_path());
    std::ofstream fout(dst_path, std::ios::binary | std::ios::trunc);
    CHECK_TRUE(fout.good(), "failed to open output 8L fixture: %s", dst_path.c_str());

    auto pad_to = [&](uint64_t target) {
        const uint64_t pos = static_cast<uint64_t>(fout.tellp());
        if (target > pos) {
            std::vector<char> zeros(static_cast<size_t>(target - pos), 0);
            fout.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
        }
    };

    fout.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    pad_to(dir_off);
    for (const auto& t : out_tensors) {
        fout.write(reinterpret_cast<const char*>(&t.entry), sizeof(OptcTensorEntry));
    }
    pad_to(meta_off);
    fout.write(meta_out.data(), static_cast<std::streamsize>(meta_out.size()));
    for (const auto& t : out_tensors) {
        pad_to(t.entry.data_offset);
        if (!t.data.empty()) {
            fout.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
        }
    }
    pad_to(cur_off);
    fout.close();
    CHECK_TRUE(fout.good(), "failed writing 8L fixture: %s", dst_path.c_str());
    return dst_path;
}

static ModelShape make_8l_shape(const std::string& /*path_8l*/) {
    ModelShape s{};
    s.name                = "qwen4_mini_m8_8l_d3b";
    s.arch_family         = ArchFamily::QWEN4_EXP;
    s.tokenizer_type      = "qwen4_bpe";
    s.chat_template       = "qwen4";
    s.norm_type           = NormType::ONE_PLUS_W;
    s.act_type            = ActType::SWIGLU;
    s.n_layers            = 8;
    s.hidden_size         = 256;
    s.vocab_size          = 512;
    s.hc_count            = 4;
    s.hc_lowrank          = 64;
    s.n_experts           = 16;
    s.moe_intermediate    = 64;
    s.shared_intermediate = 64;
    s.gdn_k_heads         = 2;
    s.gdn_v_heads         = 4;
    s.gdn_head_dim        = 128;
    s.qsa_q_heads         = 4;
    s.qsa_kv_heads        = 2;
    s.qsa_head_dim        = 256;
    s.idx_n_heads         = 4;
    s.idx_head_dim        = 128;
    s.idx_compress_ratio  = 4;
    s.idx_budget          = 16;
    s.rope_theta          = 1000000.0f;
    s.output_gate         = OutputGateType::SILU;
    s.ple_embed_dim       = 128;
    s.ple_conv_dilation   = 4;
    s.ple_layer_idx       = 1;
    s.eos_token_ids       = {507, 508};
    const LayerType lts[8] = {
        LayerType::GDN, LayerType::GDN, LayerType::GDN, LayerType::QSA,
        LayerType::GDN, LayerType::GDN, LayerType::GDN, LayerType::QSA
    };
    const uint8_t tks[8] = {6, 6, 4, 4, 6, 6, 4, 4};
    for (int i = 0; i < 8; ++i) {
        s.layer_types[i] = lts[i];
        s.layer_top_k[i] = tks[i];
    }
    s.validate();
    return s;
}

static std::vector<int32_t> make_prompt(int len, int vocab_size, uint32_t seed = 42u) {
    std::vector<int32_t> toks(static_cast<size_t>(len));
    uint32_t s = seed;
    for (int i = 0; i < len; ++i) {
        s = s * 1664525u + 1013904223u;
        // Printable ASCII token range (32..126) valid in mini_tokenizer.json
        toks[static_cast<size_t>(i)] = 32 + static_cast<int32_t>((s >> 16) % static_cast<uint32_t>(std::min(95, vocab_size - 32)));
    }
    return toks;
}

static std::vector<float> read_row0_logits(OptcEngine& eng) {
    const int V = eng.rt.shape.vocab_size;
    std::vector<float> out(static_cast<size_t>(V));
    CK(cudaMemcpy(out.data(), eng.rt.scratch.logits, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

static void check_finite_logits(const std::vector<float>& logits, const char* tag) {
    for (size_t i = 0; i < logits.size(); ++i) {
        CHECK_TRUE(std::isfinite(logits[i]), "%s: non-finite logit at idx=%zu (val=%f)", tag, i, logits[i]);
    }
}

static size_t count_f32_diff_bits(const std::vector<float>& a, const std::vector<float>& b, float& out_max_abs) {
    CHECK_TRUE(a.size() == b.size(), "logit size mismatch %zu vs %zu", a.size(), b.size());
    size_t diffs = 0;
    out_max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++diffs;
        const float d = std::fabs(a[i] - b[i]);
        if (d > out_max_abs) out_max_abs = d;
    }
    return diffs;
}

static void configure_greedy(OptcEngine& eng) {
    eng.sample_top_k              = 1;
    eng.sample_temperature        = 0.0f;
    eng.sample_top_p              = 1.0f;
    eng.sample_seed               = 12345ULL;
    eng.sample_presence_penalty   = 0.0f;
    eng.sample_frequency_penalty  = 0.0f;
    eng.sample_min_p              = 0.0f;
    eng.sample_repetition_penalty = 1.0f;
}

enum class CodecKind { K8V8, K4V4, DEFECT };

static const char* codec_name(CodecKind c) {
    switch (c) {
        case CodecKind::K8V8:   return "K8V8_4TOK_H2";
        case CodecKind::K4V4:   return "K4V4_4TOK_H2";
        case CodecKind::DEFECT: return "DEFECT544_4TOK_H2";
    }
    return "UNKNOWN";
}

static std::unique_ptr<OptcEngine> create_and_load(
    const std::string& model_path,
    const ModelShape& shape,
    CodecKind codec,
    int max_seq,
    bool cold_kv,
    bool cold_kv_prefetch,
    int hot_blocks,
    int stride_s
) {
    auto eng = std::make_unique<OptcEngine>(shape, 512ULL << 20);
    eng->cold_kv_enabled    = cold_kv;
    eng->cold_kv_prefetch   = cold_kv_prefetch;
    eng->cold_kv_hot_blocks = hot_blocks;
    eng->kv_retrieve_stride = stride_s;
    const bool k8 = (codec == CodecKind::K8V8);
    const bool k4 = (codec == CodecKind::K4V4);
    const bool df = (codec == CodecKind::DEFECT);
    eng->load_optc(
        model_path, max_seq, /*max_batch_T=*/32, /*verify=*/true,
        /*max_tc_prefill_T=*/128, /*force_k8v8_kv=*/k8,
        /*k8v8_only=*/k8, /*k4v4_only=*/k4, /*defect_only=*/df);
    configure_greedy(*eng);
    return eng;
}

// ============================================================================
// Suite 1: DeepSelect v2 (L-3 async prefetch + 0.5 lerp + price[q] + score_resident_i8)
//          across K8V8, K4V4, and DEFECT-544 + 10x Graph Determinism + decode_graph_while
// ============================================================================
static void run_suite1_deepselect_v2(const std::string& model_8l, const ModelShape& shape) {
    std::printf("\n[Suite 1] DeepSelect v2 (L-3 prefetch + 0.5 lerp + price[q] + score_resident_i8) across 3 codecs...\n");
    const auto prompt = make_prompt(640, shape.vocab_size, 1001u);

    for (CodecKind ck : {CodecKind::K8V8, CodecKind::K4V4, CodecKind::DEFECT}) {
        auto eng = create_and_load(
            model_8l, shape, ck, /*max_seq=*/1024,
            /*cold_kv=*/true, /*cold_kv_prefetch=*/true, /*hot_blocks=*/128, /*stride_s=*/1);
        CHECK_TRUE(eng->cold_kv != nullptr && eng->cold_kv->v2_enabled, "%s: ColdKvStore v2 not enabled", codec_name(ck));
        CHECK_TRUE(!eng->cold_kv_blocks_graph(), "%s: DeepSelect v2 must NOT block CUDA graphs", codec_name(ck));

        eng->capture_decode_graph(1);
        CHECK_TRUE(eng->decode_graphs.count(1) == 1, "%s: decode_graphs[1] missing", codec_name(ck));

        const int32_t first_tok = eng->prefill_tokens_chunked(prompt, 128, false);
        CHECK_TRUE(first_tok >= 0 && first_tok < shape.vocab_size, "%s: invalid prefill tok=%d", codec_name(ck), first_tok);
        check_finite_logits(read_row0_logits(*eng), codec_name(ck));

        // Save state right after prefill so we can verify 10x graphed decode determinism AND decode_graph_while parity!
        const int saved_pos = eng->save_spec_state_gpu();

        std::vector<int32_t> ref_tokens;
        std::vector<float> ref_last_logits;
        int32_t cur = first_tok;
        for (int step = 0; step < 6; ++step) {
            auto out = eng->forward_tokens_all_argmax({cur});
            CHECK_TRUE(out.size() == 1 && out[0] >= 0 && out[0] < shape.vocab_size, "%s: invalid decode tok", codec_name(ck));
            ref_tokens.push_back(out[0]);
            cur = out[0];
        }
        ref_last_logits = read_row0_logits(*eng);
        check_finite_logits(ref_last_logits, codec_name(ck));

        // Verify true q_L was saved (`d_idx_q_prev_valid_[q] == 1`) & `price[q]` finite!
        const int n_qsa = static_cast<int>(eng->qsa_layer_of_slot.size());
        std::vector<int32_t> h_qvalid(static_cast<size_t>(n_qsa), 0);
        std::vector<float>   h_price(static_cast<size_t>(n_qsa), -1.0f);
        CK(cudaMemcpy(h_qvalid.data(), eng->d_idx_q_prev_valid_, static_cast<size_t>(n_qsa) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_price.data(), eng->cold_kv->d_v2_price, static_cast<size_t>(n_qsa) * sizeof(float), cudaMemcpyDeviceToHost));
        for (int q = 0; q < n_qsa; ++q) {
            CHECK_TRUE(h_qvalid[q] == 1, "%s: d_idx_q_prev_valid[%d] == %d (expected 1)", codec_name(ck), q, h_qvalid[q]);
            CHECK_TRUE(std::isfinite(h_price[q]) && h_price[q] >= 0.0f, "%s: invalid price[%d]=%f", codec_name(ck), q, h_price[q]);
        }

        // 10x CUDA Graph Determinism check (`diff_bits == 0`!)
        for (int rep = 0; rep < 10; ++rep) {
            eng->restore_spec_state_gpu(saved_pos);
            int32_t t_in = first_tok;
            for (int step = 0; step < 6; ++step) {
                auto out = eng->forward_tokens_all_argmax({t_in});
                CHECK_TRUE(out[0] == ref_tokens[static_cast<size_t>(step)],
                           "%s: rep=%d step=%d tok mismatch %d vs %d", codec_name(ck), rep, step, out[0], ref_tokens[static_cast<size_t>(step)]);
                t_in = out[0];
            }
            const auto rep_logits = read_row0_logits(*eng);
            float max_abs = 0.0f;
            const size_t diff_bits = count_f32_diff_bits(ref_last_logits, rep_logits, max_abs);
            CHECK_TRUE(diff_bits == 0, "%s: rep=%d graph replay non-deterministic (diff_bits=%zu max_abs=%g)",
                       codec_name(ck), rep, diff_bits, max_abs);
        }

        // Verify `decode_graph_while` (`run_decode_chain_t1`) matches `decode_graphs[1]` token-for-token!
        eng->restore_spec_state_gpu(saved_pos);
        std::vector<int32_t> while_toks;
        auto chain_res = eng->run_decode_chain_t1(
            first_tok, /*max_steps=*/6, /*eos0=*/-1, /*eos1=*/-1,
            [&](int32_t tok) -> OptcEngine::ChainStepAction {
                while_toks.push_back(tok);
                return OptcEngine::ChainStepAction::CONTINUE;
            });
        (void)chain_res;
        CHECK_TRUE(while_toks == ref_tokens, "%s: decode_graph_while tokens mismatch vs decode_graphs[1]", codec_name(ck));

        std::printf("  [PASS] %-18s | q_prev_valid=1 price=[%.4f, %.4f] | 10x graph diff_bits=0 | while-chain parity=EXACT\n",
                    codec_name(ck), h_price[0], h_price[1]);
    }
}

// ============================================================================
// Suite 2: StrideKV (s=2) in CUDA Graphs (Cold-KV v2, VRAM-resident, Batched c=4)
// ============================================================================
static void run_suite2_stride_kv(const std::string& model_8l, const ModelShape& shape) {
    std::printf("\n[Suite 2] StrideKV (s=2) in CUDA Graphs (Cold-KV v2 + VRAM-resident + Batched c=4)...\n");
    const auto prompt = make_prompt(640, shape.vocab_size, 2002u);

    // 2A: Cold-KV v2 (`K8V8_4TOK_H2`) + StrideKV s=2
    {
        auto eng = create_and_load(
            model_8l, shape, CodecKind::K8V8, /*max_seq=*/1024,
            /*cold_kv=*/true, /*cold_kv_prefetch=*/true, /*hot_blocks=*/128, /*stride_s=*/2);
        eng->capture_decode_graph(1);
        const int32_t first_tok = eng->prefill_tokens_chunked(prompt, 128, false);
        const int saved_pos = eng->save_spec_state_gpu();

        auto read_stride_step = [&]() -> int32_t {
            int32_t v = -1;
            CK(cudaMemcpy(&v, eng->d_stride_step_, sizeof(int32_t), cudaMemcpyDeviceToHost));
            return v;
        };
        CHECK_TRUE(read_stride_step() == 0, "2A: d_stride_step_ expected 0 after prefill, got %d", read_stride_step());

        std::vector<int32_t> ref_toks;
        int32_t cur = first_tok;
        for (int step = 0; step < 4; ++step) {
            std::vector<float> price_before(2, 0.0f);
            int32_t hand_before = -1;
            if ((step & 1) == 1) {
                CK(cudaMemcpy(price_before.data(), eng->cold_kv->d_v2_price, 2 * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&hand_before, eng->cold_kv->layers[0].d_clock_hand, sizeof(int32_t), cudaMemcpyDeviceToHost));
            }
            const int step_pos = eng->cur_pos;
            auto out = eng->forward_tokens_all_argmax({cur});
            CHECK_TRUE(read_stride_step() == step + 1, "2A: d_stride_step_ expected %d, got %d", step + 1, read_stride_step());

            if ((step & 1) == 1) {
                int32_t xfer[3] = {-1, -1, -1};
                CK(cudaMemcpy(xfer, eng->cold_kv->d_ds_xfer_counts, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK_TRUE(xfer[0] == 0 && xfer[1] == 0 && xfer[2] == 0,
                           "2A: odd step=%d expected 0 UVA xfers, got {%d,%d,%d}", step, xfer[0], xfer[1], xfer[2]);
                std::vector<float> price_after(2, 0.0f);
                int32_t hand_after = -1;
                CK(cudaMemcpy(price_after.data(), eng->cold_kv->d_v2_price, 2 * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&hand_after, eng->cold_kv->layers[0].d_clock_hand, sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK_TRUE(price_before[0] == price_after[0] && price_before[1] == price_after[1],
                           "2A: odd step=%d mutated price[q]!", step);
                CHECK_TRUE(hand_before == hand_after, "2A: odd step=%d mutated CLOCK hand (%d -> %d)!", step, hand_before, hand_after);

                // Verify `cur_blk = step_pos >> 2` is unconditionally present in `d_prev_sparse_blks_`!
                const int B_bud = shape.idx_budget / 4;
                const int cur_blk = step_pos >> 2;
                std::vector<int32_t> sp(static_cast<size_t>(B_bud), -1);
                CK(cudaMemcpy(sp.data(), eng->d3b_prev_sparse_for_layer(0, B_bud),
                              static_cast<size_t>(B_bud) * sizeof(int32_t), cudaMemcpyDeviceToHost));
                bool has_cur = false;
                for (int b : sp) if (b == cur_blk) has_cur = true;
                CHECK_TRUE(has_cur, "2A: odd step=%d missing cur_blk=%d in sparse set", step, cur_blk);
            }
            ref_toks.push_back(out[0]);
            cur = out[0];
        }
        const auto ref_logits = read_row0_logits(*eng);
        check_finite_logits(ref_logits, "2A StrideKV Cold-KV v2");

        // 10x replay determinism
        for (int rep = 0; rep < 10; ++rep) {
            eng->restore_spec_state_gpu(saved_pos);
            int32_t t_in = first_tok;
            for (int step = 0; step < 4; ++step) {
                auto out = eng->forward_tokens_all_argmax({t_in});
                CHECK_TRUE(out[0] == ref_toks[static_cast<size_t>(step)], "2A: rep=%d step=%d mismatch", rep, step);
                t_in = out[0];
            }
            float max_abs = 0.0f;
            const size_t diff_bits = count_f32_diff_bits(ref_logits, read_row0_logits(*eng), max_abs);
            CHECK_TRUE(diff_bits == 0, "2A: rep=%d diff_bits=%zu", rep, diff_bits);
        }

        // `decode_graph_while` parity
        eng->restore_spec_state_gpu(saved_pos);
        std::vector<int32_t> while_toks;
        (void)eng->run_decode_chain_t1(
            first_tok, /*max_steps=*/4, /*eos0=*/-1, /*eos1=*/-1,
            [&](int32_t tok) -> OptcEngine::ChainStepAction {
                while_toks.push_back(tok);
                return OptcEngine::ChainStepAction::CONTINUE;
            });
        CHECK_TRUE(while_toks == ref_toks, "2A: decode_graph_while mismatch vs decode_graphs[1]");
        std::printf("  [PASS] 2A Cold-KV v2 StrideKV(s=2)  | odd xfer={0,0,0} | 0 CLOCK/price mut | 10x diff_bits=0 | while=EXACT\n");
    }

    // 2B: VRAM-resident `K8V8` + StrideKV s=2
    {
        auto eng = create_and_load(
            model_8l, shape, CodecKind::K8V8, /*max_seq=*/1024,
            /*cold_kv=*/false, /*cold_kv_prefetch=*/false, /*hot_blocks=*/0, /*stride_s=*/2);
        eng->capture_decode_graph(1);
        const int32_t first_tok = eng->prefill_tokens_chunked(prompt, 128, false);
        const int saved_pos = eng->save_spec_state_gpu();

        std::vector<int32_t> ref_toks;
        int32_t cur = first_tok;
        for (int step = 0; step < 4; ++step) {
            auto out = eng->forward_tokens_all_argmax({cur});
            int32_t stp = -1;
            CK(cudaMemcpy(&stp, eng->d_stride_step_, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_TRUE(stp == step + 1, "2B: d_stride_step_ expected %d, got %d", step + 1, stp);
            ref_toks.push_back(out[0]);
            cur = out[0];
        }
        const auto ref_logits = read_row0_logits(*eng);
        check_finite_logits(ref_logits, "2B StrideKV VRAM");

        for (int rep = 0; rep < 10; ++rep) {
            eng->restore_spec_state_gpu(saved_pos);
            int32_t t_in = first_tok;
            for (int step = 0; step < 4; ++step) {
                auto out = eng->forward_tokens_all_argmax({t_in});
                CHECK_TRUE(out[0] == ref_toks[static_cast<size_t>(step)], "2B: rep=%d step=%d mismatch", rep, step);
                t_in = out[0];
            }
            float max_abs = 0.0f;
            const size_t diff_bits = count_f32_diff_bits(ref_logits, read_row0_logits(*eng), max_abs);
            CHECK_TRUE(diff_bits == 0, "2B: rep=%d diff_bits=%zu", rep, diff_bits);
        }

        eng->restore_spec_state_gpu(saved_pos);
        std::vector<int32_t> while_toks;
        (void)eng->run_decode_chain_t1(
            first_tok, /*max_steps=*/4, /*eos0=*/-1, /*eos1=*/-1,
            [&](int32_t tok) -> OptcEngine::ChainStepAction {
                while_toks.push_back(tok);
                return OptcEngine::ChainStepAction::CONTINUE;
            });
        CHECK_TRUE(while_toks == ref_toks, "2B: decode_graph_while mismatch vs decode_graphs[1]");
        std::printf("  [PASS] 2B VRAM-res   StrideKV(s=2)  | step 0->4 | 10x diff_bits=0 | while=EXACT\n");
    }

    // 2C: VRAM-resident Batched `c=4` + StrideKV s=2 (`batch_decode_graphs_`)
    {
        auto eng = create_and_load(
            model_8l, shape, CodecKind::K8V8, /*max_seq=*/512,
            /*cold_kv=*/false, /*cold_kv_prefetch=*/false, /*hot_blocks=*/0, /*stride_s=*/2);
        eng->init_batch_engine_scratch();
        const auto sinfo = eng->solo_recurrent_slab_info();
        const auto kv_mode = eng->kv_mode_for_batch();
        const int n_qsa = sinfo.n_qsa_layers;
        const int max_slots = 4;

        // Setup VMM paged KV pool & lazy slot state slab (identical to Qwen4Runner::init_batch_resources)
        const size_t hkv   = static_cast<size_t>(shape.qsa_kv_heads);
        const size_t d_idx = static_cast<size_t>(shape.idx_head_dim);
        std::array<size_t, kPagedKvMaxSubTensors> sub_bytes{};
        sub_bytes[0] = hkv * 128ULL * 2048ULL;
        sub_bytes[1] = hkv * 128ULL * 8ULL * sizeof(float);
        sub_bytes[2] = 128ULL * (d_idx / 4ULL) * sizeof(int32_t);
        sub_bytes[3] = 128ULL * sizeof(float);

        VmmPagedBlockPool kv_pool;
        PagedKvPoolConfig pcfg{};
        pcfg.max_slots                  = max_slots;
        pcfg.max_pages_per_slot         = 4;
        pcfg.total_pages                = max_slots * 2;
        pcfg.page_tokens                = kPagedKvPageTokens;
        pcfg.num_layers                 = n_qsa;
        pcfg.num_sub_tensors            = 4;
        pcfg.sub_tensor_bytes           = sub_bytes;
        pcfg.device                     = 0;
        pcfg.force_cuda_malloc_fallback = true;
        CHECK_TRUE(kv_pool.init(pcfg), "2C: VmmPagedBlockPool::init failed: %s", kv_pool.last_error().c_str());

        SlotStateSlabConfig scfg{};
        scfg.max_slots                  = max_slots;
        scfg.slot_bytes                 = sinfo.total_bytes;
        scfg.solo_slot0_alias           = static_cast<void*>(sinfo.base_ptr);
        scfg.device                     = 0;
        scfg.force_cuda_malloc_fallback = true;
        LazySlotStateSlab state_slab;
        CHECK_TRUE(state_slab.init(scfg), "2C: LazySlotStateSlab::init failed: %s", state_slab.last_error().c_str());

        std::vector<int32_t> slot_lens = {24, 28, 32, 26}; // all > idx_budget=16!
        std::vector<std::vector<int32_t>> slot_prompts(max_slots);
        std::vector<int32_t> flat_toks;
        q4_batch::Qwen4BatchStepMetaDevice pmeta{};
        for (int i = 0; i < q4_batch::kQwen4BatchMaxTokBudget; ++i) pmeta.row_to_slot[i] = -1;
        for (int i = 0; i < q4_batch::kQwen4BatchMaxSlots; ++i) { pmeta.seq_slot_id[i] = -1; pmeta.emit_slot_id[i] = -1; }
        int row = 0;
        for (int sid = 0; sid < max_slots; ++sid) {
            void* sptr = nullptr;
            CHECK_TRUE(state_slab.acquire_slot(sid, sptr, /*zero_on_acquire=*/true), "2C: acquire_slot failed");
            std::vector<int32_t> pages;
            CHECK_TRUE(kv_pool.alloc_pages_for_slot(sid, 1, pages, 0ULL), "2C: alloc_pages_for_slot failed");
            CHECK_TRUE(kv_pool.sync_slot_block_table_to_device(sid, eng->st_main), "2C: sync_slot_block_table failed");
            slot_prompts[sid] = make_prompt(slot_lens[sid], shape.vocab_size, 3000u + static_cast<uint32_t>(sid));
            pmeta.seq_slot_id[sid]   = sid;
            pmeta.seq_row_start[sid] = row;
            for (int t = 0; t < slot_lens[sid]; ++t) {
                pmeta.row_to_slot[row] = sid;
                pmeta.row_pos[row]     = t;
                flat_toks.push_back(slot_prompts[sid][static_cast<size_t>(t)]);
                ++row;
            }
            pmeta.emit_row_idx[sid] = row - 1;
            pmeta.emit_slot_id[sid] = sid;
            pmeta.emit_pos[sid]     = slot_lens[sid] - 1;
        }
        pmeta.seq_row_start[max_slots] = row;
        pmeta.n_rows = row;
        pmeta.n_seqs = max_slots;
        pmeta.n_emit = max_slots;
        CHECK_TRUE(state_slab.sync_slot_ptrs_to_device(eng->st_main), "2C: sync_slot_ptrs_to_device failed");

        const PagedKvDeviceView dv = kv_pool.device_view();
        q4_batch::Qwen4BatchQsaKvDesc kv_desc{};
        static_assert(sizeof(PagedKvDeviceView) == sizeof(q4_batch::Qwen4BatchQsaKvDesc));
        std::memcpy(&kv_desc, &dv, sizeof(kv_desc));

        q4_batch::Qwen4BatchStateSlabDesc slab_desc{};
        slab_desc.d_slot_ptrs           = state_slab.d_slot_ptrs();
        slab_desc.off_gdn_S             = sinfo.off_gdn_S;
        slab_desc.gdn_s_layer_bytes     = sinfo.gdn_s_layer_bytes;
        slab_desc.off_gdn_conv          = sinfo.off_gdn_conv;
        slab_desc.gdn_conv_layer_bytes  = sinfo.gdn_conv_layer_bytes;
        slab_desc.off_ple_conv          = sinfo.off_ple_conv;
        slab_desc.off_idx_k_raw         = sinfo.off_idx_k_raw;
        slab_desc.idx_k_raw_layer_bytes = sinfo.idx_k_raw_layer_bytes;
        slab_desc.n_gdn_layers          = sinfo.n_gdn_layers;
        slab_desc.n_qsa_layers          = sinfo.n_qsa_layers;
        slab_desc.max_slots             = max_slots;

        std::vector<q4_batch::Qwen4BatchSampleParamsDevice> sp_rows(max_slots);
        for (int sid = 0; sid < max_slots; ++sid) {
            sp_rows[sid].top_k = 1;
            sp_rows[sid].temperature = 0.0f;
            sp_rows[sid].top_p = 1.0f;
            sp_rows[sid].repetition_penalty = 1.0f;
        }
        std::vector<int32_t> cur_toks(max_slots, 0);
        eng->run_batched_varlen_step(
            row, max_slots, max_slots, 31, flat_toks.data(), pmeta, sp_rows.data(),
            nullptr, 0, nullptr, nullptr, kv_desc, slab_desc, kv_mode, nullptr, cur_toks.data());

        int32_t bstep = -1;
        CK(cudaMemcpy(&bstep, eng->d_batch_stride_step_, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_TRUE(bstep == 0, "2C: expected d_batch_stride_step_ == 0 after varlen prefill, got %d", bstep);

        for (int step = 0; step < 4; ++step) {
            q4_batch::Qwen4BatchStepMetaDevice dmeta{};
            for (int i = 0; i < q4_batch::kQwen4BatchMaxTokBudget; ++i) dmeta.row_to_slot[i] = -1;
            for (int i = 0; i < q4_batch::kQwen4BatchMaxSlots; ++i) { dmeta.seq_slot_id[i] = -1; dmeta.emit_slot_id[i] = -1; }
            for (int sid = 0; sid < max_slots; ++sid) {
                dmeta.row_to_slot[sid] = sid;
                dmeta.row_pos[sid]     = slot_lens[sid] + step;
            }
            dmeta.n_rows = max_slots;
            dmeta.n_emit = max_slots;
            std::vector<int32_t> next_toks(max_slots, -1);
            eng->run_batched_decode_step(
                max_slots, cur_toks.data(), dmeta, sp_rows.data(),
                nullptr, 0, nullptr, nullptr, kv_desc, slab_desc, kv_mode, nullptr, next_toks.data());
            CK(cudaMemcpy(&bstep, eng->d_batch_stride_step_, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_TRUE(bstep == step + 1, "2C: expected d_batch_stride_step_ == %d, got %d", step + 1, bstep);
            for (int sid = 0; sid < max_slots; ++sid) {
                CHECK_TRUE(next_toks[sid] >= 0 && next_toks[sid] < shape.vocab_size,
                           "2C: invalid batched tok=%d at step=%d slot=%d", next_toks[sid], step, sid);
            }
            cur_toks = next_toks;
        }
        eng->destroy_batch_graphs();
        std::printf("  [PASS] 2C Batched c=4 StrideKV(s=2) | batch_decode_graphs_ step 0->4 valid!\n");
    }
}

// ============================================================================
// Suite 3: Row-Major Layer-Grouped Prefill (`layer_prefill`) Parity + 0 Readbacks
// ============================================================================
static void run_suite3_layer_prefill(const std::string& model_8l, const ModelShape& shape) {
    std::printf("\n[Suite 3] Row-Major Layer-Grouped Prefill (`layer_prefill`) 0-bit exact parity + 0 readbacks...\n");
    // Prompt = 768 tokens (2 pages). With n_qsa=2, hot_blocks=128 (vram_kv_pages=1 -> total_hot_pages=2):
    //   width = min(2, 2 / 2) = 1 < 2 -> 2 row-major passes of 4 layers each!
    const auto prompt = make_prompt(768, shape.vocab_size, 3003u);

    auto set_tail_pages_env = [](const char* val) {
#if defined(_WIN32)
        _putenv_s("OPTC_K4V4_TAIL_PAGES", val ? val : "");
#else
        if (val && *val) setenv("OPTC_K4V4_TAIL_PAGES", val, 1);
        else unsetenv("OPTC_K4V4_TAIL_PAGES");
#endif
    };

    for (CodecKind ck : {CodecKind::K8V8, CodecKind::K4V4, CodecKind::DEFECT}) {
        // 1-pass VRAM-resident reference (tail_pages=0 to match Cold-KV v2 full-codec quantization)
        set_tail_pages_env("0");
        auto ref_vram = create_and_load(
            model_8l, shape, ck, /*max_seq=*/1024,
            /*cold_kv=*/false, /*cold_kv_prefetch=*/false, /*hot_blocks=*/0, /*stride_s=*/1);
        set_tail_pages_env("");
        const int32_t vram_tok = ref_vram->prefill_tokens_chunked(prompt, 128, false);
        const auto vram_logits = read_row0_logits(*ref_vram);
        check_finite_logits(vram_logits, codec_name(ck));

        // Verify width == n_qsa keeps standard 1-pass prefill unchanged (`hot_blocks=256` -> `vram_kv_pages=2`)
        auto ref_1p = create_and_load(
            model_8l, shape, ck, /*max_seq=*/1024,
            /*cold_kv=*/true, /*cold_kv_prefetch=*/true, /*hot_blocks=*/256, /*stride_s=*/1);
        CHECK_TRUE(!ref_1p->should_use_layer_prefill(static_cast<int>(prompt.size())),
                   "%s: 1-pass reference unexpectedly triggered layer_prefill", codec_name(ck));
        const int32_t ref_1p_tok = ref_1p->prefill_tokens_chunked(prompt, 128, false);
        CHECK_TRUE(ref_1p_tok == vram_tok, "%s: 1-pass Cold-KV v2 tok=%d != VRAM ref tok=%d", codec_name(ck), ref_1p_tok, vram_tok);

        // 2-pass Row-Major `layer_prefill` (`hot_blocks=128` -> `vram_kv_pages=1`, `width=1 < 2`, 2 passes, 0 readbacks!)
        auto lp_eng = create_and_load(
            model_8l, shape, ck, /*max_seq=*/1024,
            /*cold_kv=*/true, /*cold_kv_prefetch=*/true, /*hot_blocks=*/128, /*stride_s=*/1);
        CHECK_TRUE(lp_eng->should_use_layer_prefill(static_cast<int>(prompt.size())),
                   "%s: expected should_use_layer_prefill(768) == true", codec_name(ck));
        const int32_t lp_tok = lp_eng->prefill_tokens_chunked(prompt, 128, false);
        const auto lp_logits = read_row0_logits(*lp_eng);
        check_finite_logits(lp_logits, codec_name(ck));

        CHECK_TRUE(lp_eng->last_layer_prefill_passes_ == 2,
                   "%s: expected 2 passes, got %d", codec_name(ck), lp_eng->last_layer_prefill_passes_);
        CHECK_TRUE(lp_eng->last_layer_prefill_width_ == 1,
                   "%s: expected width=1, got %d", codec_name(ck), lp_eng->last_layer_prefill_width_);
        CHECK_TRUE(lp_eng->last_layer_prefill_readbacks_ == 0,
                   "%s: expected 0 prefill readbacks, got %llu",
                   codec_name(ck), static_cast<unsigned long long>(lp_eng->last_layer_prefill_readbacks_));

        float max_abs = 0.0f;
        const size_t diff_bits = count_f32_diff_bits(vram_logits, lp_logits, max_abs);
        CHECK_TRUE(lp_tok == vram_tok && diff_bits == 0,
                   "%s: layer_prefill mismatch vs 1-pass VRAM ref (tok=%d vs %d, diff_bits=%zu max_abs=%g)",
                   codec_name(ck), lp_tok, vram_tok, diff_bits, max_abs);

        // Verify post-layer_prefill Cold-KV v2 graphed decode reads back flushed UVA pages cleanly!
        lp_eng->capture_decode_graph(1);
        int32_t cur = lp_tok;
        for (int step = 0; step < 4; ++step) {
            auto out = lp_eng->forward_tokens_all_argmax({cur});
            CHECK_TRUE(out.size() == 1 && out[0] >= 0 && out[0] < shape.vocab_size,
                       "%s: invalid post-layer_prefill decode tok=%d", codec_name(ck), out[0]);
            cur = out[0];
        }
        check_finite_logits(read_row0_logits(*lp_eng), codec_name(ck));

        std::printf("  [PASS] %-18s | passes=%d width=%d readbacks=%llu | tok=%d==%d | vs VRAM 1-pass diff_bits=%zu max_abs=%.3e\n",
                    codec_name(ck),
                    lp_eng->last_layer_prefill_passes_,
                    lp_eng->last_layer_prefill_width_,
                    static_cast<unsigned long long>(lp_eng->last_layer_prefill_readbacks_),
                    lp_tok, vram_tok, diff_bits, max_abs);
    }
}

// ============================================================================
// Suite 4: Zero Regression on v1 `--cold-kv` (`cold_kv_prefetch == false && stride == 1`)
// ============================================================================
static void run_suite4_v1_zero_regression(const std::string& model_8l, const ModelShape& shape) {
    std::printf("\n[Suite 4] Zero Regression on v1 --cold-kv (cold_kv_prefetch=0, stride=1)...\n");
    const auto prompt = make_prompt(640, shape.vocab_size, 4004u);

    auto ref_vram = create_and_load(
        model_8l, shape, CodecKind::K8V8, /*max_seq=*/1024,
        /*cold_kv=*/false, /*cold_kv_prefetch=*/false, /*hot_blocks=*/0, /*stride_s=*/1);
    auto v1_cold = create_and_load(
        model_8l, shape, CodecKind::K8V8, /*max_seq=*/1024,
        /*cold_kv=*/true, /*cold_kv_prefetch=*/false, /*hot_blocks=*/128, /*stride_s=*/1);

    // Zero extra VRAM / zero D3b allocations when disabled
    CHECK_TRUE(v1_cold->cold_kv != nullptr && !v1_cold->cold_kv->v2_enabled, "v1 cold-kv should not enable v2");
    CHECK_TRUE(v1_cold->d_pf_h_in_ == nullptr && v1_cold->d_stride_step_ == nullptr && v1_cold->d_prev_sparse_blks_ == nullptr,
               "v1 cold-kv unexpectedly allocated D3b scratch");
    CHECK_TRUE(ref_vram->d_pf_h_in_ == nullptr && ref_vram->d_stride_step_ == nullptr && ref_vram->d_prev_sparse_blks_ == nullptr,
               "VRAM-resident baseline unexpectedly allocated D3b scratch");

    // Prefill the initial `idx_budget=16` dense prefix first so both VRAM-resident K8V8 and v1 --cold-kv
    // use the identical sparse kernel on [16..639] (no `mixed_causal_prefill` kernel split difference) -> 0-bit exact!
    std::vector<int32_t> dense_prefix(prompt.begin(), prompt.begin() + shape.idx_budget);
    std::vector<int32_t> sparse_tail(prompt.begin() + shape.idx_budget, prompt.end());
    (void)ref_vram->prefill_tokens(dense_prefix, /*skip_head=*/true);
    (void)v1_cold->prefill_tokens(dense_prefix, /*skip_head=*/true);
    int32_t t_ref  = ref_vram->prefill_tokens_chunked(sparse_tail, 128, false);
    int32_t t_cold = v1_cold->prefill_tokens_chunked(sparse_tail, 128, false);
    float max_abs = 0.0f;
    const size_t pf_diff = count_f32_diff_bits(read_row0_logits(*ref_vram), read_row0_logits(*v1_cold), max_abs);
    CHECK_TRUE(t_ref == t_cold && pf_diff == 0,
               "v1 cold-kv prefill drift vs VRAM K8V8: tok %d vs %d, diff_bits=%zu max_abs=%g", t_ref, t_cold, pf_diff, max_abs);

    for (int step = 0; step < 6; ++step) {
        auto o_ref  = ref_vram->forward_tokens_all_argmax({t_ref});
        auto o_cold = v1_cold->forward_tokens_all_argmax({t_cold});
        CHECK_TRUE(o_ref[0] == o_cold[0], "v1 cold-kv decode step=%d tok mismatch %d vs %d", step, o_ref[0], o_cold[0]);
        t_ref  = o_ref[0];
        t_cold = o_cold[0];
    }
    const size_t dec_diff = count_f32_diff_bits(read_row0_logits(*ref_vram), read_row0_logits(*v1_cold), max_abs);
    CHECK_TRUE(dec_diff == 0, "v1 cold-kv decode drift vs VRAM K8V8: diff_bits=%zu max_abs=%g", dec_diff, max_abs);
    std::printf("  [PASS] v1 --cold-kv zero regression | 0 B D3b scratch | prefill+6x decode diff_bits=0!\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string src_4l;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0) {
            src_4l = argv[++i];
        }
    }
    if (src_4l.empty()) {
        const char* candidates[] = {
            "test_tmp/qwen4_mini_m8.jane",
            "build/test_tmp/qwen4_mini_m8.jane",
            "../test_tmp/qwen4_mini_m8.jane"
        };
        for (const char* c : candidates) {
            if (std::filesystem::exists(c)) {
                src_4l = c;
                break;
            }
        }
    }
    CHECK_TRUE(!src_4l.empty() && std::filesystem::exists(src_4l),
               "pass --model <path/to/qwen4_mini_m8.jane> (or run gen_mini_jane_fixture first)");

    const std::string model_8l = (std::filesystem::path(src_4l).parent_path() / "qwen4_mini_8l_d3b.jane").string();
    clone_mini_jane_to_8l(src_4l, model_8l);
    const ModelShape shape = make_8l_shape(model_8l);

    std::printf("=== Track D3b (`A7-v2`) Phase 4: Qwen4 DeepSelect v2 + StrideKV(s=2) + layer_prefill ===\n");
    std::printf("Model: %s (n_layers=%d, H=%d, Hq=%d, Hkv=%d, idx_budget=%d)\n",
                model_8l.c_str(), shape.n_layers, shape.hidden_size, shape.qsa_q_heads, shape.qsa_kv_heads, shape.idx_budget);

    run_suite1_deepselect_v2(model_8l, shape);
    run_suite2_stride_kv(model_8l, shape);
    run_suite3_layer_prefill(model_8l, shape);
    run_suite4_v1_zero_regression(model_8l, shape);

    std::printf("\n[ALL PASS] Track D3b Qwen4 DeepSelect v2 + StrideKV(s=2) + Row-Major layer_prefill verified!\n");
    return 0;
}
