// Pure C++20 CPU unit test & cross-language CLI verifier for `include/optc/vision_section.hpp`.
// Zero CUDA headers.

#include "optc/vision_section.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

static int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg) << "\n";      \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define EXPECT_EQ(a, b, msg)                                                                    \
    do {                                                                                        \
        if ((a) != (b)) {                                                                       \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg)               \
                      << " (got " << (a) << ", expected " << (b) << ")\n";                      \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

struct TensorBuf {
    std::string name;
    optc::QuantFormat fmt;
    std::vector<uint32_t> shape;
    std::vector<uint8_t> bytes;
};

static TensorBuf make_tensor(const std::string& name, optc::QuantFormat fmt,
                             const std::vector<uint32_t>& shape, uint8_t seed) {
    uint64_t elems = 1;
    for (uint32_t d : shape) elems *= d;
    const uint64_t eb = (fmt == optc::QuantFormat::FP32) ? 4ULL : 2ULL;
    TensorBuf t;
    t.name = name;
    t.fmt = fmt;
    t.shape = shape;
    t.bytes.resize(static_cast<size_t>(elems * eb));
    for (size_t i = 0; i < t.bytes.size(); ++i) {
        t.bytes[i] = static_cast<uint8_t>((i * 31u + seed) & 0xFFu);
    }
    return t;
}

static std::vector<TensorBuf> build_canonical_tensors(const optc::VisionSectionConfig& cfg,
                                                      const std::string& drop_name = "") {
    std::vector<TensorBuf> out;
    auto push = [&](TensorBuf tb) {
        if (!drop_name.empty() && tb.name == drop_name) return;
        out.push_back(std::move(tb));
    };

    const uint32_t H = static_cast<uint32_t>(cfg.hidden_size);
    const uint32_t I = static_cast<uint32_t>(cfg.intermediate_size);
    const uint32_t P = static_cast<uint32_t>(cfg.patch_dim());
    const uint32_t M = static_cast<uint32_t>(cfg.merged_hidden_size());
    const uint32_t T = static_cast<uint32_t>(cfg.text_hidden_size);
    const optc::QuantFormat wf = cfg.weight_dtype;

    push(make_tensor("vision.patch_embed.weight", wf, {H, P}, 1));
    if (cfg.arch != optc::VisionArch::PIXTRAL) {
        push(make_tensor("vision.patch_embed.bias", optc::QuantFormat::FP32, {H}, 2));
    }
    if (cfg.use_abs_pos_embed) {
        const uint32_t n_pos = (cfg.arch == optc::VisionArch::MUSE_VISION && cfg.image_size > 0)
            ? static_cast<uint32_t>((cfg.image_size / cfg.patch_size) * (cfg.image_size / cfg.patch_size))
            : 16u;
        push(make_tensor("vision.pos_embed.weight", wf, {n_pos, H}, 3));
    }
    if (cfg.arch == optc::VisionArch::PIXTRAL) {
        push(make_tensor("vision.pre_norm.weight", optc::QuantFormat::FP32, {H}, 4));
    }

    for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const std::string pfx = "vision.blocks." + std::to_string(i) + ".";
        const uint8_t s = static_cast<uint8_t>(10 + i * 7);
        push(make_tensor(pfx + "norm1.weight", optc::QuantFormat::FP32, {H}, s));
        if (!cfg.use_rms_norm) {
            push(make_tensor(pfx + "norm1.bias", optc::QuantFormat::FP32, {H}, static_cast<uint8_t>(s + 1)));
        }
        push(make_tensor(pfx + "attn.qkv.weight", wf, {3u * H, H}, static_cast<uint8_t>(s + 2)));
        if (!cfg.use_rms_norm) {
            push(make_tensor(pfx + "attn.qkv.bias", optc::QuantFormat::FP32, {3u * H}, static_cast<uint8_t>(s + 3)));
        }
        push(make_tensor(pfx + "attn.proj.weight", wf, {H, H}, static_cast<uint8_t>(s + 4)));
        if (!cfg.use_rms_norm) {
            push(make_tensor(pfx + "attn.proj.bias", optc::QuantFormat::FP32, {H}, static_cast<uint8_t>(s + 5)));
        }
        push(make_tensor(pfx + "norm2.weight", optc::QuantFormat::FP32, {H}, static_cast<uint8_t>(s + 6)));
        if (!cfg.use_rms_norm) {
            push(make_tensor(pfx + "norm2.bias", optc::QuantFormat::FP32, {H}, static_cast<uint8_t>(s + 7)));
        }

        if (cfg.use_swiglu) {
            push(make_tensor(pfx + "mlp.gate_up.weight", wf, {2u * I, H}, static_cast<uint8_t>(s + 8)));
            push(make_tensor(pfx + "mlp.down.weight", wf, {H, I}, static_cast<uint8_t>(s + 9)));
        } else {
            push(make_tensor(pfx + "mlp.fc1.weight", wf, {I, H}, static_cast<uint8_t>(s + 8)));
            push(make_tensor(pfx + "mlp.fc1.bias", optc::QuantFormat::FP32, {I}, static_cast<uint8_t>(s + 9)));
            push(make_tensor(pfx + "mlp.fc2.weight", wf, {H, I}, static_cast<uint8_t>(s + 10)));
            push(make_tensor(pfx + "mlp.fc2.bias", optc::QuantFormat::FP32, {H}, static_cast<uint8_t>(s + 11)));
        }
    }

    if (cfg.arch == optc::VisionArch::MUSE_VISION) {
        push(make_tensor("vision.post_norm.weight", optc::QuantFormat::FP32, {H}, 70));
        push(make_tensor("vision.post_norm.bias", optc::QuantFormat::FP32, {H}, 71));
    }

    if (cfg.arch == optc::VisionArch::QWEN_VL) {
        push(make_tensor("vision.merger.norm.weight", optc::QuantFormat::FP32, {H}, 80));
        push(make_tensor("vision.merger.norm.bias", optc::QuantFormat::FP32, {H}, 81));
        push(make_tensor("vision.merger.fc1.weight", wf, {M, M}, 82));
        push(make_tensor("vision.merger.fc1.bias", optc::QuantFormat::FP32, {M}, 83));
        push(make_tensor("vision.merger.fc2.weight", wf, {T, M}, 84));
        push(make_tensor("vision.merger.fc2.bias", optc::QuantFormat::FP32, {T}, 85));
    } else {
        push(make_tensor("vision.projector.fc1.weight", wf, {T, M}, 90));
        push(make_tensor("vision.projector.fc1.bias", optc::QuantFormat::FP32, {T}, 91));
        push(make_tensor("vision.projector.fc2.weight", wf, {T, T}, 92));
        push(make_tensor("vision.projector.fc2.bias", optc::QuantFormat::FP32, {T}, 93));
    }
    return out;
}

static void write_container(const std::filesystem::path& p,
                            const std::vector<TensorBuf>& tensors,
                            const std::string& meta_json) {
    optc::OptcWriter wr;
    for (const auto& t : tensors) {
        wr.add_tensor(t.name, t.fmt, t.shape, t.bytes.data(), t.bytes.size());
    }
    wr.write(p.string(), meta_json);
}

static optc::VisionSectionConfig make_cfg(optc::VisionArch arch) {
    optc::VisionSectionConfig cfg{};
    cfg.arch = arch;
    cfg.hidden_size = 32;
    cfg.intermediate_size = 64;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.patch_size = 4;
    cfg.in_channels = 3;
    cfg.weight_dtype = optc::QuantFormat::BF16;

    if (arch == optc::VisionArch::MUSE_VISION) {
        cfg.arch_raw = "siglip_vision_model";
        cfg.image_size = 16;
        cfg.spatial_merge_size = 1;
        cfg.text_hidden_size = 128;
        cfg.use_rms_norm = false;
        cfg.use_swiglu = false;
        cfg.use_2d_rope = false;
        cfg.use_abs_pos_embed = true;
        cfg.image_placeholder_token = "<|image|>";
        cfg.image_token_id = 200010;
    } else if (arch == optc::VisionArch::PIXTRAL) {
        cfg.arch_raw = "pixtral";
        cfg.image_size = 32;
        cfg.spatial_merge_size = 1;
        cfg.text_hidden_size = 96;
        cfg.layer_norm_eps = 1e-5f;
        cfg.use_rms_norm = true;
        cfg.use_swiglu = true;
        cfg.use_2d_rope = true;
        cfg.use_abs_pos_embed = false;
        cfg.mean[0] = 0.48145466f; cfg.mean[1] = 0.4578275f; cfg.mean[2] = 0.40821073f;
        cfg.std[0]  = 0.26862954f; cfg.std[1]  = 0.26130258f; cfg.std[2]  = 0.27577711f;
        cfg.image_placeholder_token = "[IMG]";
        cfg.image_token_id = 10;
    } else {
        cfg.arch_raw = "qwen3_vl";
        cfg.image_size = 0;
        cfg.spatial_merge_size = 2;
        cfg.temporal_patch_size = 2;
        cfg.text_hidden_size = 64;
        cfg.use_rms_norm = false;
        cfg.use_swiglu = false;
        cfg.use_2d_rope = true;
        cfg.use_abs_pos_embed = true;
        cfg.image_placeholder_token = "<|image_pad|>";
        cfg.image_token_id = 151655;
    }
    return cfg;
}

static void test_enum_and_config() {
    EXPECT_EQ(static_cast<uint8_t>(optc::VisionArch::UNKNOWN), 0, "UNKNOWN==0");
    EXPECT_EQ(static_cast<uint8_t>(optc::VisionArch::MUSE_VISION), 1, "MUSE_VISION==1");
    EXPECT_EQ(static_cast<uint8_t>(optc::VisionArch::PIXTRAL), 2, "PIXTRAL==2");
    EXPECT_EQ(static_cast<uint8_t>(optc::VisionArch::QWEN_VL), 3, "QWEN_VL==3");

    EXPECT_TRUE(std::string(optc::vision_arch_name(optc::VisionArch::MUSE_VISION)) == "muse_vision", "name muse_vision");
    EXPECT_TRUE(std::string(optc::vision_arch_name(optc::VisionArch::PIXTRAL)) == "pixtral", "name pixtral");
    EXPECT_TRUE(std::string(optc::vision_arch_name(optc::VisionArch::QWEN_VL)) == "qwen_vl", "name qwen_vl");
    EXPECT_TRUE(std::string(optc::vision_arch_name(optc::VisionArch::UNKNOWN)) == "unknown", "name unknown");

    optc::VisionArch a = optc::VisionArch::UNKNOWN;
    EXPECT_TRUE(optc::parse_vision_arch("muse_vision", a) && a == optc::VisionArch::MUSE_VISION, "parse muse_vision");
    EXPECT_TRUE(optc::parse_vision_arch("SigLIP-Vision-Model", a) && a == optc::VisionArch::MUSE_VISION, "parse siglip alias");
    EXPECT_TRUE(optc::parse_vision_arch("PIXTRAL", a) && a == optc::VisionArch::PIXTRAL, "parse pixtral");
    EXPECT_TRUE(optc::parse_vision_arch("qwen3_vl", a) && a == optc::VisionArch::QWEN_VL, "parse qwen3_vl");
    EXPECT_TRUE(!optc::parse_vision_arch("clip_bogus", a) && a == optc::VisionArch::UNKNOWN, "reject unknown arch");

    // JSON round-trip
    for (auto arch : {optc::VisionArch::MUSE_VISION, optc::VisionArch::PIXTRAL, optc::VisionArch::QWEN_VL}) {
        const auto orig = make_cfg(arch);
        std::string err;
        EXPECT_TRUE(orig.validate(err), "orig.validate() should pass: " + err);
        const std::string js = orig.to_json();
        optc::JsonVal jv;
        EXPECT_TRUE(optc::parse_json_root_public(js, jv), "parse to_json");
        optc::VisionSectionConfig parsed{};
        EXPECT_TRUE(optc::VisionSectionConfig::parse_from_json(jv, parsed, err), "parse_from_json: " + err);
        EXPECT_EQ(static_cast<int>(parsed.arch), static_cast<int>(orig.arch), "roundtrip arch");
        EXPECT_EQ(parsed.hidden_size, orig.hidden_size, "roundtrip hidden_size");
        EXPECT_EQ(parsed.text_hidden_size, orig.text_hidden_size, "roundtrip text_hidden_size");
        EXPECT_EQ(parsed.spatial_merge_size, orig.spatial_merge_size, "roundtrip spatial_merge_size");
        EXPECT_EQ(parsed.use_swiglu, orig.use_swiglu, "roundtrip use_swiglu");
        EXPECT_EQ(parsed.use_rms_norm, orig.use_rms_norm, "roundtrip use_rms_norm");
        EXPECT_EQ(parsed.use_2d_rope, orig.use_2d_rope, "roundtrip use_2d_rope");
        EXPECT_EQ(parsed.use_abs_pos_embed, orig.use_abs_pos_embed, "roundtrip use_abs_pos_embed");
        EXPECT_TRUE(parsed.image_placeholder_token == orig.image_placeholder_token, "roundtrip placeholder");
        EXPECT_EQ(parsed.image_token_id, orig.image_token_id, "roundtrip image_token_id");
    }

    // Invalid config fail-closed
    auto bad = make_cfg(optc::VisionArch::MUSE_VISION);
    bad.num_attention_heads = 3; // does not divide 32
    std::string err;
    EXPECT_TRUE(!bad.validate(err), "non-divisible heads must fail validate()");

    auto bad_img = make_cfg(optc::VisionArch::MUSE_VISION);
    bad_img.image_size = 8196; // > 8192 cap
    EXPECT_TRUE(!bad_img.validate(err), "image_size > 8192 must fail validate()");
}

static void test_standalone_and_embedded(const std::filesystem::path& tmpdir) {
    // 1) All 3 standalone vision sections
    for (auto arch : {optc::VisionArch::MUSE_VISION, optc::VisionArch::PIXTRAL, optc::VisionArch::QWEN_VL}) {
        auto cfg = make_cfg(arch);
        if (arch == optc::VisionArch::PIXTRAL) cfg.weight_dtype = optc::QuantFormat::FP16;
        auto tensors = build_canonical_tensors(cfg);
        const std::string meta = "{\"schema_version\":2,\"section\":\"vision\",\"vision_config\":" + cfg.to_json() + "}";
        const auto fpath = tmpdir / (std::string("standalone_") + optc::vision_arch_name(arch) + ".jane");
        write_container(fpath, tensors, meta);

        optc::VisionSectionReader rd(fpath.string());
        std::string err;
        EXPECT_TRUE(rd.has_vision(), "standalone has_vision");
        EXPECT_TRUE(rd.is_standalone_section(), "standalone is_standalone_section");
        EXPECT_EQ(static_cast<int>(rd.config().arch), static_cast<int>(arch), "standalone arch");
        EXPECT_TRUE(rd.validate_tensors(err), "standalone validate_tensors: " + err);
        EXPECT_TRUE(rd.validate_against_text_hidden(cfg.text_hidden_size, err), "text_hidden exact: " + err);
        EXPECT_TRUE(!rd.validate_against_text_hidden(cfg.text_hidden_size + 64, err), "text_hidden mismatch must fail");
        EXPECT_TRUE(rd.verify_checksums(err), "standalone verify_checksums: " + err);
        EXPECT_EQ(rd.vision_tensor_names().size(), tensors.size(), "vision_tensor_names count");
        EXPECT_TRUE(rd.total_vision_bytes() > 0, "total_vision_bytes > 0");
    }

    // 2) Embedded vision.* inside a main .jane file alongside text weights
    {
        auto cfg = make_cfg(optc::VisionArch::QWEN_VL);
        auto tensors = build_canonical_tensors(cfg);
        tensors.push_back(make_tensor("embed_tokens.weight", optc::QuantFormat::BF16, {64, 64}, 99));
        const std::string meta = "{\"schema_version\":2,\"arch\":\"qwen4\",\"vision_config\":" + cfg.to_json() + "}";
        const auto fpath = tmpdir / "embedded_main.jane";
        write_container(fpath, tensors, meta);

        optc::VisionSectionReader rd(fpath.string());
        std::string err;
        EXPECT_TRUE(rd.has_vision(), "embedded has_vision");
        EXPECT_TRUE(!rd.is_standalone_section(), "embedded !is_standalone_section");
        EXPECT_TRUE(rd.validate_tensors(err), "embedded validate_tensors: " + err);
        EXPECT_TRUE(rd.verify_checksums(err), "embedded verify_checksums: " + err);
        EXPECT_EQ(rd.vision_tensor_names().size(), tensors.size() - 1, "embedded excludes non-vision tensors");
    }

    // 3) Text-only main .jane (no vision)
    {
        std::vector<TensorBuf> tensors;
        tensors.push_back(make_tensor("embed_tokens.weight", optc::QuantFormat::BF16, {64, 64}, 5));
        const auto fpath = tmpdir / "text_only.jane";
        write_container(fpath, tensors, "{\"schema_version\":2,\"arch\":\"qwen4\"}");

        optc::VisionSectionReader rd(fpath.string());
        EXPECT_TRUE(!rd.has_vision(), "text_only !has_vision");
        EXPECT_TRUE(!rd.is_standalone_section(), "text_only !is_standalone_section");
        std::string err;
        EXPECT_TRUE(!rd.validate_tensors(err), "text_only validate_tensors returns false");
    }

    // 4) Embedded vision.* WITHOUT vision_config metadata -> fails closed!
    {
        auto cfg = make_cfg(optc::VisionArch::MUSE_VISION);
        auto tensors = build_canonical_tensors(cfg);
        const auto fpath = tmpdir / "embedded_no_meta.jane";
        write_container(fpath, tensors, "{\"schema_version\":2,\"arch\":\"muse\"}");

        optc::VisionSectionReader rd(fpath.string());
        std::string err;
        EXPECT_TRUE(rd.has_vision(), "embedded_no_meta detects vision.*");
        EXPECT_TRUE(!rd.validate_tensors(err), "embedded_no_meta validate_tensors must fail");
    }

    // 5) Missing required tensor -> fails closed!
    {
        auto cfg = make_cfg(optc::VisionArch::PIXTRAL);
        auto tensors = build_canonical_tensors(cfg, "vision.blocks.1.mlp.gate_up.weight");
        const std::string meta = "{\"schema_version\":2,\"section\":\"vision\",\"vision_config\":" + cfg.to_json() + "}";
        const auto fpath = tmpdir / "missing_tensor.jane";
        write_container(fpath, tensors, meta);

        optc::VisionSectionReader rd(fpath.string());
        std::string err;
        EXPECT_TRUE(!rd.validate_tensors(err), "missing required tensor must fail");
    }

    // 6) Bit-flip corruption -> verify_checksums fails closed!
    {
        auto cfg = make_cfg(optc::VisionArch::MUSE_VISION);
        auto tensors = build_canonical_tensors(cfg);
        const std::string meta = "{\"schema_version\":2,\"section\":\"vision\",\"vision_config\":" + cfg.to_json() + "}";
        const auto fpath = tmpdir / "corrupt.jane";
        write_container(fpath, tensors, meta);

        // Flip 1 byte inside vision.patch_embed.weight (close rd0 first so Windows file share allows write)
        uint64_t flip_off = 0;
        {
            optc::VisionSectionReader rd0(fpath.string());
            flip_off = rd0.tensor_entry("vision.patch_embed.weight").data_offset;
        }
        {
            std::fstream fs(fpath, std::ios::in | std::ios::out | std::ios::binary);
            EXPECT_TRUE(fs.is_open(), "corrupt test fstream must open");
            fs.seekg(static_cast<std::streamoff>(flip_off));
            char b = 0;
            fs.read(&b, 1);
            b ^= 0x55;
            fs.seekp(static_cast<std::streamoff>(flip_off));
            fs.write(&b, 1);
            fs.flush();
            EXPECT_TRUE(fs.good(), "corrupt test fstream write must succeed");
        }

        optc::VisionSectionReader rd(fpath.string());
        std::string err;
        EXPECT_TRUE(rd.validate_tensors(err), "structural check passes before checksum");
        EXPECT_TRUE(!rd.verify_checksums(err), "bit-flip must fail verify_checksums()");
    }

    // 7) MUSE_VISION pos_embed with n_patches + 1 CLS row -> fails closed!
    {
        auto cfg = make_cfg(optc::VisionArch::MUSE_VISION);
        auto tensors = build_canonical_tensors(cfg, "vision.pos_embed.weight");
        const uint32_t n_patches = static_cast<uint32_t>((cfg.image_size / cfg.patch_size) * (cfg.image_size / cfg.patch_size));
        tensors.push_back(make_tensor("vision.pos_embed.weight", cfg.weight_dtype, {n_patches + 1u, static_cast<uint32_t>(cfg.hidden_size)}, 33));
        const std::string meta = "{\"schema_version\":2,\"section\":\"vision\",\"vision_config\":" + cfg.to_json() + "}";
        const auto fpath = tmpdir / "cls_pos_embed.jane";
        write_container(fpath, tensors, meta);

        optc::VisionSectionReader rd(fpath.string());
        std::string err;
        EXPECT_TRUE(!rd.validate_tensors(err), "n_patches + 1 CLS row in pos_embed must fail validate_tensors()");
    }

    // 8) OptcReader header bounds & duplicate tensor name fail-closed checks
    {
        auto cfg = make_cfg(optc::VisionArch::MUSE_VISION);
        auto tensors = build_canonical_tensors(cfg);
        const std::string meta = "{\"schema_version\":2,\"section\":\"vision\",\"vision_config\":" + cfg.to_json() + "}";
        const auto fpath = tmpdir / "bad_hdr.jane";
        write_container(fpath, tensors, meta);

        // Corrupt total_file_bytes != actual file size
        {
            std::fstream fs(fpath, std::ios::in | std::ios::out | std::ios::binary);
            optc::OptcFileHeader hdr{};
            fs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            hdr.total_file_bytes += 256;
            fs.seekp(0);
            fs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        }
        bool threw = false;
        try {
            optc::OptcReader rd(fpath.string());
        } catch (const std::exception&) {
            threw = true;
        }
        EXPECT_TRUE(threw, "OptcReader must reject total_file_bytes != file_size");

        // Duplicate tensor name must be rejected by OptcReader
        const auto dup_path = tmpdir / "dup_name.jane";
        std::vector<TensorBuf> dup_tensors;
        dup_tensors.push_back(make_tensor("vision.dup.weight", optc::QuantFormat::FP32, {4}, 1));
        dup_tensors.push_back(make_tensor("vision.dup.weight", optc::QuantFormat::FP32, {4}, 2));
        write_container(dup_path, dup_tensors, "{\"schema_version\":2}");
        threw = false;
        try {
            optc::OptcReader rd(dup_path.string());
        } catch (const std::exception&) {
            threw = true;
        }
        EXPECT_TRUE(threw, "OptcReader must reject duplicate tensor names");

        // Tensor data_offset < header.data_offset must be rejected by VisionSectionReader::validate_tensors
        const auto pre_data_path = tmpdir / "pre_data_off.jane";
        write_container(pre_data_path, tensors, meta);
        {
            std::fstream fs(pre_data_path, std::ios::in | std::ios::out | std::ios::binary);
            optc::OptcFileHeader hdr{};
            fs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            fs.seekg(static_cast<std::streamoff>(hdr.directory_offset));
            optc::OptcTensorEntry ent{};
            fs.read(reinterpret_cast<char*>(&ent), sizeof(ent));
            ent.data_offset = 0; // < hdr.data_offset (still 256-aligned)
            fs.seekp(static_cast<std::streamoff>(hdr.directory_offset));
            fs.write(reinterpret_cast<const char*>(&ent), sizeof(ent));
        }
        optc::VisionSectionReader rd_pre(pre_data_path.string());
        std::string err;
        EXPECT_TRUE(!rd_pre.validate_tensors(err), "data_offset < header.data_offset must fail validate_tensors()");
    }
}

static int verify_external_file(const std::string& path,
                                const std::string& expected_arch_str,
                                int32_t expected_text_hidden) {
    try {
        optc::VisionArch expected_arch = optc::VisionArch::UNKNOWN;
        if (!optc::parse_vision_arch(expected_arch_str, expected_arch)) {
            std::cerr << "[FAIL] invalid expected_arch: " << expected_arch_str << "\n";
            return 2;
        }
        optc::VisionSectionReader rd(path);
        std::string err;
        if (!rd.has_vision() || !rd.is_standalone_section()) {
            std::cerr << "[FAIL] file is not a standalone vision section: " << path << "\n";
            return 3;
        }
        if (rd.config().arch != expected_arch) {
            std::cerr << "[FAIL] arch mismatch: got " << optc::vision_arch_name(rd.config().arch)
                      << " expected " << expected_arch_str << "\n";
            return 4;
        }
        if (!rd.validate_tensors(err)) {
            std::cerr << "[FAIL] validate_tensors failed: " << err << "\n";
            return 5;
        }
        if (!rd.validate_against_text_hidden(expected_text_hidden, err)) {
            std::cerr << "[FAIL] validate_against_text_hidden failed: " << err << "\n";
            return 6;
        }
        std::string mismatch_err;
        if (rd.validate_against_text_hidden(expected_text_hidden + 128, mismatch_err)) {
            std::cerr << "[FAIL] validate_against_text_hidden did NOT fail closed on wrong hidden size!\n";
            return 7;
        }
        if (!rd.verify_checksums(err)) {
            std::cerr << "[FAIL] verify_checksums failed: " << err << "\n";
            return 8;
        }
        std::cout << "[PASS] C++ VisionSectionReader verified " << path
                  << " arch=" << optc::vision_arch_name(rd.config().arch)
                  << " tensors=" << rd.vision_tensor_names().size()
                  << " text_hidden=" << rd.config().text_hidden_size
                  << " bytes=" << rd.total_vision_bytes() << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] exception verifying " << path << ": " << ex.what() << "\n";
        return 9;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::string(argv[1]) == "--verify-file") {
        return verify_external_file(argv[2], argv[3], std::stoi(argv[4]));
    }

    test_enum_and_config();

    const auto tmpdir = std::filesystem::temp_directory_path() / "phylotic_test_vision_section";
    std::error_code ec;
    std::filesystem::remove_all(tmpdir, ec);
    std::filesystem::create_directories(tmpdir, ec);

    try {
        test_standalone_and_embedded(tmpdir);
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] uncaught exception: " << ex.what() << "\n";
        ++g_failures;
    }

    std::filesystem::remove_all(tmpdir, ec);

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_vision_section had " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "[PASS] test_vision_section: all C++20 VisionSectionReader tests passed!\n";
    return 0;
}
