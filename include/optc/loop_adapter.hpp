#pragma once
// Option C Self-Contained Recurrent-Depth Loop Adapter (`loop_adapter.hpp`)
// Supports pre-folded 4-stream HyperConnection loop sidecars (`loop_adapter_mlx.{json,safetensors}`),
// including Open-Channel v4 `mlx/default_t{2,3}` and `sushi/default_t{2,3}` adapters for Qwen4-35B-A3B.
//
// Design invariants:
//   - Zero external dependencies (pure C++20 safetensors + JSON loader, zero cuBLAS handle).
//   - Operates natively on OptcEngine's BF16 4-stream residual highway `dX[T, 4 * H]` (`H = 2048`),
//     with all RMS norms and `rms_match` reductions accumulated in FP32 per stream `s in 0..3`.
//   - Dual-path BF16 linear projections (100% CUDA-graphable, 0B register spills on sm_120a):
//       * `T <= 16`: vectorized warp/block-reduce BF16 GEMV (wide-K block-reduce for `N <= 512, K >= 2048`,
//                    coalesced 1-warp-per-row `uint2` GEMV for `N = 8192, K = 128`).
//       * `T >  16`: Blackwell BF16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//                    (`BM=16, BN=16, BK=64`, 4 split-K warps, bank-conflict-free shared memory).
//   - Single contiguous 256B-aligned VRAM allocation for weights and a separate contiguous 256B-aligned
//     scratch buffer (`d_anchor`, `d_s_prev`, `d_cat`, `d_mid`, `d_delta`, `d_mixed`, `d_rms_a`).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace optc {

static constexpr int kLoopMaxLayers   = 96;
static constexpr int kLoopHcCount     = 4;
static constexpr int kLoopHiddenSize  = 2048;
static constexpr int kLoopStreamWidth = kLoopHcCount * kLoopHiddenSize; // 8192
static constexpr uint64_t kLoopAlign  = 256;

struct LoopConfig {
    int num_passes       = 1;     // Total core passes (1 = disabled; 2 for default_t2, 3 for default_t3)
    int core_start       = 12;    // Inclusive
    int core_end         = 28;    // Exclusive (layers 12..27 inclusive)
    int hc_count         = kLoopHcCount;
    int hidden_size      = kLoopHiddenSize;
    int entry_rank       = 128;
    int mixer_rank       = 128;
    bool mul_ref_rms     = false; // false: s_hat_mode == "rms_match", true: "mul_ref_rms"
    bool delta_rms_match = true;
    bool sushi_compat    = false;
    float eps            = 1e-6f;
    float loop_cd_omega  = 0.0f;
    bool loop_cd_ref_first  = true;
    bool loop_cd_rms_global = false;
    std::vector<int> mixer_layers; // Typically [15, 19, 23, 27]
};

namespace loop_detail {

inline void cuda_check(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("LoopAdapter CUDA error at ") + file + ":" + std::to_string(line) +
            " — " + cudaGetErrorString(err));
    }
}

#define OPTC_LOOP_CK(expr) ::optc::loop_detail::cuda_check((expr), __FILE__, __LINE__)

inline uint64_t align_up(uint64_t v, uint64_t align = kLoopAlign) noexcept {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

inline uint16_t f32_to_bf16_rn_host(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t exp = u & 0x7F800000u;
    if (exp == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        // Canonicalize NaN
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x00007FFFu + lsb;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32_host(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

// ============================================================================
// Pure C++20 Minimal JSON Reader (brace-aware, zero external dependencies)
// ============================================================================
struct JsonCursor {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() noexcept {
        while (pos < s.size() &&
               (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
            ++pos;
        }
    }

    bool eof() noexcept {
        skip_ws();
        return pos >= s.size();
    }

    char peek() noexcept {
        skip_ws();
        return pos < s.size() ? s[pos] : '\0';
    }

    bool consume(char c) noexcept {
        skip_ws();
        if (pos < s.size() && s[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            const char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                const char e = s[pos++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 > s.size()) return false;
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s[pos++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
                            else return false;
                        }
                        if (code < 0x80u) out.push_back(static_cast<char>(code));
                        else out.push_back('?');
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_int64(int64_t& out) {
        skip_ws();
        if (pos >= s.size()) return false;
        const char* beg = s.c_str() + pos;
        char* endp = nullptr;
        out = std::strtoll(beg, &endp, 10);
        if (endp == beg) return false;
        pos = static_cast<size_t>(endp - s.c_str());
        return true;
    }

    bool parse_double(double& out) {
        skip_ws();
        if (pos >= s.size()) return false;
        const char* beg = s.c_str() + pos;
        char* endp = nullptr;
        out = std::strtod(beg, &endp);
        if (endp == beg) return false;
        pos = static_cast<size_t>(endp - s.c_str());
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s.compare(pos, 4, "true") == 0) {
            pos += 4;
            out = true;
            return true;
        }
        if (s.compare(pos, 5, "false") == 0) {
            pos += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool parse_int64_array(std::vector<int64_t>& out) {
        out.clear();
        if (!consume('[')) return false;
        if (consume(']')) return true;
        for (;;) {
            int64_t v = 0;
            if (!parse_int64(v)) return false;
            out.push_back(v);
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

    bool skip_value(int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (pos >= s.size()) return false;
        const char c = s[pos];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == 't' && s.compare(pos, 4, "true") == 0)  { pos += 4; return true; }
        if (c == 'f' && s.compare(pos, 5, "false") == 0) { pos += 5; return true; }
        if (c == 'n' && s.compare(pos, 4, "null") == 0)  { pos += 4; return true; }
        double num = 0.0;
        return parse_double(num);
    }
};

struct StTensorEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;
    uint64_t data_end   = 0;

    int64_t numel() const noexcept {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }

    uint64_t nbytes() const noexcept {
        return data_end >= data_begin ? (data_end - data_begin) : 0ULL;
    }
};

class SafetensorsReader {
public:
    explicit SafetensorsReader(const std::filesystem::path& path) : path_(path) {
        std::ifstream in(path_, std::ios::binary);
        if (!in) throw std::runtime_error("SafetensorsReader: cannot open " + path_.string());

        uint64_t hdr_len = 0;
        in.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
        if (!in || hdr_len == 0 || hdr_len > (128ULL << 20)) {
            throw std::runtime_error("SafetensorsReader: invalid header length in " + path_.string());
        }

        std::string hdr(static_cast<size_t>(hdr_len), '\0');
        in.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!in) throw std::runtime_error("SafetensorsReader: truncated header in " + path_.string());

        data_base_ = 8ULL + hdr_len;

        JsonCursor cur{hdr, 0};
        if (!cur.consume('{')) {
            throw std::runtime_error("SafetensorsReader: malformed JSON header in " + path_.string());
        }
        if (cur.consume('}')) return;

        for (;;) {
            std::string key;
            if (!cur.parse_string(key) || !cur.consume(':')) {
                throw std::runtime_error("SafetensorsReader: invalid key in " + path_.string());
            }
            if (key == "__metadata__") {
                if (!cur.skip_value()) {
                    throw std::runtime_error("SafetensorsReader: invalid __metadata__ in " + path_.string());
                }
            } else {
                StTensorEntry entry;
                entry.name = key;
                if (!cur.consume('{')) {
                    throw std::runtime_error("SafetensorsReader: expected object for tensor " + key);
                }
                if (!cur.consume('}')) {
                    for (;;) {
                        std::string fk;
                        if (!cur.parse_string(fk) || !cur.consume(':')) {
                            throw std::runtime_error("SafetensorsReader: invalid field in tensor " + key);
                        }
                        if (fk == "dtype") {
                            if (!cur.parse_string(entry.dtype)) {
                                throw std::runtime_error("SafetensorsReader: invalid dtype for " + key);
                            }
                        } else if (fk == "shape") {
                            if (!cur.parse_int64_array(entry.shape)) {
                                throw std::runtime_error("SafetensorsReader: invalid shape for " + key);
                            }
                        } else if (fk == "data_offsets") {
                            std::vector<int64_t> offs;
                            if (!cur.parse_int64_array(offs) || offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0]) {
                                throw std::runtime_error("SafetensorsReader: invalid data_offsets for " + key);
                            }
                            entry.data_begin = static_cast<uint64_t>(offs[0]);
                            entry.data_end   = static_cast<uint64_t>(offs[1]);
                        } else {
                            if (!cur.skip_value()) {
                                throw std::runtime_error("SafetensorsReader: invalid field value in " + key);
                            }
                        }
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) {
                            throw std::runtime_error("SafetensorsReader: expected ',' in tensor " + key);
                        }
                    }
                }
                index_[entry.name] = entries_.size();
                entries_.push_back(std::move(entry));
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
                throw std::runtime_error("SafetensorsReader: expected ',' in header of " + path_.string());
            }
        }
    }

    bool contains(const std::string& name) const noexcept {
        return index_.find(name) != index_.end();
    }

    const StTensorEntry& at(const std::string& name) const {
        auto it = index_.find(name);
        if (it == index_.end()) {
            throw std::runtime_error("SafetensorsReader: missing tensor '" + name + "' in " + path_.string());
        }
        return entries_[it->second];
    }

    const std::vector<StTensorEntry>& entries() const noexcept { return entries_; }

    void read_raw(const StTensorEntry& e, void* dst) const {
        std::ifstream in(path_, std::ios::binary);
        if (!in) throw std::runtime_error("SafetensorsReader: cannot reopen " + path_.string());
        in.seekg(static_cast<std::streamoff>(data_base_ + e.data_begin));
        in.read(static_cast<char*>(dst), static_cast<std::streamsize>(e.nbytes()));
        if (!in) throw std::runtime_error("SafetensorsReader: short read for tensor '" + e.name + "'");
    }

private:
    std::filesystem::path path_;
    uint64_t data_base_ = 0;
    std::vector<StTensorEntry> entries_;
    std::unordered_map<std::string, size_t> index_;
};

inline bool parse_loop_config_json(const std::string& text, LoopConfig& cfg, int& file_num_passes,
                                   std::string& err_out) {
    JsonCursor cur{text, 0};
    if (!cur.consume('{')) {
        err_out = "loop_adapter_mlx.json: expected root JSON object";
        return false;
    }
    bool saw_num_passes = false;
    file_num_passes = 0;
    if (cur.consume('}')) {
        err_out = "loop_adapter_mlx.json: empty JSON object";
        return false;
    }
    for (;;) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) {
            err_out = "loop_adapter_mlx.json: malformed key/colon";
            return false;
        }
        if (key == "num_passes") {
            int64_t v = 0;
            if (!cur.parse_int64(v)) { err_out = "invalid num_passes"; return false; }
            file_num_passes = static_cast<int>(v);
            saw_num_passes = true;
        } else if (key == "core_start") {
            int64_t v = 0;
            if (!cur.parse_int64(v)) { err_out = "invalid core_start"; return false; }
            cfg.core_start = static_cast<int>(v);
        } else if (key == "core_end") {
            int64_t v = 0;
            if (!cur.parse_int64(v)) { err_out = "invalid core_end"; return false; }
            cfg.core_end = static_cast<int>(v);
        } else if (key == "hc_count") {
            int64_t v = 0;
            if (!cur.parse_int64(v)) { err_out = "invalid hc_count"; return false; }
            cfg.hc_count = static_cast<int>(v);
        } else if (key == "hidden_size") {
            int64_t v = 0;
            if (!cur.parse_int64(v)) { err_out = "invalid hidden_size"; return false; }
            cfg.hidden_size = static_cast<int>(v);
        } else if (key == "entry_rank") {
            int64_t v = 0;
            if (!cur.parse_int64(v)) { err_out = "invalid entry_rank"; return false; }
            cfg.entry_rank = static_cast<int>(v);
        } else if (key == "mixer_rank") {
            int64_t v = 0;
            if (!cur.parse_int64(v)) { err_out = "invalid mixer_rank"; return false; }
            cfg.mixer_rank = static_cast<int>(v);
        } else if (key == "s_hat_mode") {
            std::string s;
            if (!cur.parse_string(s)) { err_out = "invalid s_hat_mode"; return false; }
            if (s == "rms_match") cfg.mul_ref_rms = false;
            else if (s == "mul_ref_rms") cfg.mul_ref_rms = true;
            else { err_out = "unsupported s_hat_mode: " + s; return false; }
        } else if (key == "mixer_source") {
            std::string s;
            if (!cur.parse_string(s)) { err_out = "invalid mixer_source"; return false; }
            if (s != "core_exit") { err_out = "unsupported mixer_source: " + s; return false; }
        } else if (key == "delta_rms_match") {
            bool b = true;
            if (!cur.parse_bool(b)) { err_out = "invalid delta_rms_match"; return false; }
            cfg.delta_rms_match = b;
        } else if (key == "sushi_compat") {
            bool b = false;
            if (!cur.parse_bool(b)) { err_out = "invalid sushi_compat"; return false; }
            cfg.sushi_compat = b;
        } else if (key == "eps" || key == "rms_norm_eps") {
            double d = 1e-6;
            if (!cur.parse_double(d)) { err_out = "invalid eps"; return false; }
            cfg.eps = static_cast<float>(d);
        } else if (key == "loop_cd_omega") {
            double d = 0.0;
            if (!cur.parse_double(d)) { err_out = "invalid loop_cd_omega"; return false; }
            cfg.loop_cd_omega = static_cast<float>(d);
        } else if (key == "loop_cd_ref") {
            std::string s;
            if (!cur.parse_string(s)) { err_out = "invalid loop_cd_ref"; return false; }
            cfg.loop_cd_ref_first = (s == "first");
        } else if (key == "loop_cd_rms_mode") {
            std::string s;
            if (!cur.parse_string(s)) { err_out = "invalid loop_cd_rms_mode"; return false; }
            cfg.loop_cd_rms_global = (s == "global");
        } else if (key == "mixer_layers") {
            std::vector<int64_t> arr;
            if (!cur.parse_int64_array(arr)) { err_out = "invalid mixer_layers"; return false; }
            cfg.mixer_layers.clear();
            cfg.mixer_layers.reserve(arr.size());
            for (int64_t v : arr) cfg.mixer_layers.push_back(static_cast<int>(v));
        } else {
            if (!cur.skip_value()) {
                err_out = "malformed value for key: " + key;
                return false;
            }
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) {
            err_out = "loop_adapter_mlx.json: expected ',' or '}'";
            return false;
        }
    }
    if (!saw_num_passes) {
        err_out = "loop_adapter_mlx.json: missing required 'num_passes'";
        return false;
    }
    return true;
}

inline std::filesystem::path resolve_bundle_dir(const std::filesystem::path& input, int requested_depth) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_regular_file(input, ec) && input.extension() == ".safetensors") {
        return input.parent_path();
    }
    if (fs::is_regular_file(input / "loop_adapter_mlx.safetensors", ec) &&
        fs::is_regular_file(input / "loop_adapter_mlx.json", ec)) {
        return input;
    }

    std::vector<fs::path> candidates;
    if (requested_depth >= 2) {
        const std::string variant = "default_t" + std::to_string(requested_depth);
        candidates.push_back(input / "mlx" / variant);
        candidates.push_back(input / "sushi" / variant);
    }
    candidates.push_back(input / "loop");
    candidates.push_back(input / "mlx" / "default_t2");
    candidates.push_back(input / "sushi" / "default_t2");
    candidates.push_back(input / "mlx" / "default_t3");
    candidates.push_back(input / "sushi" / "default_t3");

    for (const auto& c : candidates) {
        if (fs::is_regular_file(c / "loop_adapter_mlx.safetensors", ec) &&
            fs::is_regular_file(c / "loop_adapter_mlx.json", ec)) {
            return c;
        }
    }
    return {};
}

inline std::vector<float> read_f32_vec(const SafetensorsReader& sf, const std::string& name,
                                       int64_t expect_elems, uint64_t& bytes_read) {
    const auto& t = sf.at(name);
    if (t.numel() != expect_elems) {
        throw std::runtime_error("LoopAdapter: tensor '" + name + "' has " + std::to_string(t.numel()) +
                                 " elements, expected " + std::to_string(expect_elems));
    }
    bytes_read += t.nbytes();
    std::vector<float> out(static_cast<size_t>(expect_elems));
    if (t.dtype == "F32") {
        if (t.nbytes() != static_cast<uint64_t>(expect_elems) * 4ULL) {
            throw std::runtime_error("LoopAdapter: byte-length mismatch for F32 tensor '" + name + "'");
        }
        sf.read_raw(t, out.data());
    } else if (t.dtype == "BF16") {
        if (t.nbytes() != static_cast<uint64_t>(expect_elems) * 2ULL) {
            throw std::runtime_error("LoopAdapter: byte-length mismatch for BF16 tensor '" + name + "'");
        }
        std::vector<uint16_t> raw(static_cast<size_t>(expect_elems));
        sf.read_raw(t, raw.data());
        for (size_t i = 0; i < raw.size(); ++i) out[i] = bf16_to_f32_host(raw[i]);
    } else {
        throw std::runtime_error("LoopAdapter: unsupported dtype '" + t.dtype + "' for '" + name + "'");
    }
    return out;
}

// Reads BF16/F32 matrix stored as [rows, cols] and transposes to row-major [cols, rows] (N=cols, K=rows)
// for y = x @ W^T.
inline std::vector<uint16_t> read_bf16_transposed(const SafetensorsReader& sf, const std::string& name,
                                                  int64_t rows, int64_t cols, uint64_t& bytes_read) {
    const auto& t = sf.at(name);
    if (t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols) {
        throw std::runtime_error("LoopAdapter: tensor '" + name + "' shape mismatch (expected [" +
                                 std::to_string(rows) + ", " + std::to_string(cols) + "])");
    }
    const uint64_t count = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    bytes_read += t.nbytes();
    std::vector<uint16_t> src(static_cast<size_t>(count));
    if (t.dtype == "BF16") {
        if (t.nbytes() != count * 2ULL) {
            throw std::runtime_error("LoopAdapter: byte-length mismatch for BF16 tensor '" + name + "'");
        }
        sf.read_raw(t, src.data());
    } else if (t.dtype == "F32") {
        if (t.nbytes() != count * 4ULL) {
            throw std::runtime_error("LoopAdapter: byte-length mismatch for F32 tensor '" + name + "'");
        }
        std::vector<float> f32(static_cast<size_t>(count));
        sf.read_raw(t, f32.data());
        for (size_t i = 0; i < f32.size(); ++i) src[i] = f32_to_bf16_rn_host(f32[i]);
    } else {
        throw std::runtime_error("LoopAdapter: unsupported dtype '" + t.dtype + "' for '" + name + "'");
    }

    std::vector<uint16_t> dst(static_cast<size_t>(count));
    for (int64_t r = 0; r < rows; ++r) {
        const size_t src_row = static_cast<size_t>(r * cols);
        for (int64_t c = 0; c < cols; ++c) {
            dst[static_cast<size_t>(c * rows + r)] = src[src_row + static_cast<size_t>(c)];
        }
    }
    return dst;
}

} // namespace loop_detail

// ============================================================================
// CUDA Kernels (100% CUDA-Graphable, 0B Spills on sm_120a)
// ============================================================================
namespace loop_kernels {

static constexpr int kBlockThreads   = 256;
static constexpr int kElemsPerThread = kLoopHiddenSize / kBlockThreads; // 2048 / 256 = 8
static_assert(kLoopHiddenSize % kBlockThreads == 0, "kLoopHiddenSize must be a multiple of 256");

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? smem[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void block_reduce_sum2_256(float v0, float v1, float (&smem)[2][8],
                                                      float& out0, float& out1) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v0 = warp_reduce_sum(v0);
    v1 = warp_reduce_sum(v1);
    if (lane == 0) {
        smem[0][warp] = v0;
        smem[1][warp] = v1;
    }
    __syncthreads();
    if (warp == 0) {
        float w0 = (lane < 8) ? smem[0][lane] : 0.0f;
        float w1 = (lane < 8) ? smem[1][lane] : 0.0f;
        w0 = warp_reduce_sum(w0);
        w1 = warp_reduce_sum(w1);
        if (lane == 0) {
            smem[0][0] = w0;
            smem[1][0] = w1;
        }
    }
    __syncthreads();
    out0 = smem[0][0];
    out1 = smem[1][0];
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// ----------------------------------------------------------------------------
// 1) WorkspaceEntry Prep Kernel (BF16 anchor & s_prev -> BF16 cat[T, 16384] + FP32 mixed[T, 8192] + rms_a[T, 4])
//    1 CTA (256 threads) per (token t, stream h in 0..3), 8 contiguous elems/thread via 16B uint4/float4.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void loop_workspace_entry_prep_kernel(
    const __nv_bfloat16* __restrict__ anchor,     // [T, 8192]
    const __nv_bfloat16* __restrict__ s_prev,     // [T, 8192]
    const float*         __restrict__ norm_s_1p,  // [8192]
    const float*         __restrict__ norm_a_1p,  // [8192]
    const float*         __restrict__ gs_tanh,    // [8192]
    bool mul_ref_rms,
    float eps,
    __nv_bfloat16*       __restrict__ cat_bf16,   // [T, 16384] = [ns | na]
    float*               __restrict__ mixed_f32,  // [T, 8192]
    float*               __restrict__ rms_a_out   // [T, 4]
) {
    __shared__ float smem[2][8];
    const int t   = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y); // 0..3
    const int tid = static_cast<int>(threadIdx.x);
    const int d0  = tid * 8;

    const size_t row_off    = static_cast<size_t>(t) * kLoopStreamWidth;
    const size_t stream_off = static_cast<size_t>(h) * kLoopHiddenSize;

    const uint4 ra = *reinterpret_cast<const uint4*>(anchor + row_off + stream_off + d0);
    const uint4 rs = *reinterpret_cast<const uint4*>(s_prev + row_off + stream_off + d0);
    const auto* ba = reinterpret_cast<const __nv_bfloat162*>(&ra);
    const auto* bs = reinterpret_cast<const __nv_bfloat162*>(&rs);

    float sum_a2 = 0.0f;
    float sum_s2 = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fa = __bfloat1622float2(ba[p]);
        const float2 fs = __bfloat1622float2(bs[p]);
        sum_a2 = fmaf(fa.x, fa.x, fmaf(fa.y, fa.y, sum_a2));
        sum_s2 = fmaf(fs.x, fs.x, fmaf(fs.y, fs.y, sum_s2));
    }

    float tot_a2 = 0.0f, tot_s2 = 0.0f;
    block_reduce_sum2_256(sum_a2, sum_s2, smem, tot_a2, tot_s2);
    const float inv_h     = 1.0f / static_cast<float>(kLoopHiddenSize);
    const float rms_a     = sqrtf(tot_a2 * inv_h + eps);
    const float inv_rms_a = 1.0f / rms_a;
    const float inv_rms_s = rsqrtf(tot_s2 * inv_h + eps);
    if (tid == 0) {
        rms_a_out[static_cast<size_t>(t) * kLoopHcCount + h] = rms_a;
    }

    const float4 nsw0 = __ldg(reinterpret_cast<const float4*>(norm_s_1p + stream_off + d0));
    const float4 nsw1 = __ldg(reinterpret_cast<const float4*>(norm_s_1p + stream_off + d0 + 4));
    const float4 naw0 = __ldg(reinterpret_cast<const float4*>(norm_a_1p + stream_off + d0));
    const float4 naw1 = __ldg(reinterpret_cast<const float4*>(norm_a_1p + stream_off + d0 + 4));

    const float nsw[8] = {nsw0.x, nsw0.y, nsw0.z, nsw0.w, nsw1.x, nsw1.y, nsw1.z, nsw1.w};
    const float naw[8] = {naw0.x, naw0.y, naw0.z, naw0.w, naw1.x, naw1.y, naw1.z, naw1.w};

    float ns[8];
    __nv_bfloat162 out_s[4];
    __nv_bfloat162 out_a[4];
    float sum_ns2 = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fa = __bfloat1622float2(ba[p]);
        const float2 fs = __bfloat1622float2(bs[p]);
        const float s0 = fs.x * inv_rms_s * nsw[2 * p + 0];
        const float s1 = fs.y * inv_rms_s * nsw[2 * p + 1];
        const float a0 = fa.x * inv_rms_a * naw[2 * p + 0];
        const float a1 = fa.y * inv_rms_a * naw[2 * p + 1];
        ns[2 * p + 0] = s0;
        ns[2 * p + 1] = s1;
        sum_ns2 = fmaf(s0, s0, fmaf(s1, s1, sum_ns2));
        out_s[p] = __floats2bfloat162_rn(s0, s1);
        out_a[p] = __floats2bfloat162_rn(a0, a1);
    }

    __nv_bfloat16* cat_s = cat_bf16 + static_cast<size_t>(t) * (2 * kLoopStreamWidth) + stream_off + d0;
    __nv_bfloat16* cat_a = cat_s + kLoopStreamWidth;
    *reinterpret_cast<uint4*>(cat_s) = *reinterpret_cast<const uint4*>(out_s);
    *reinterpret_cast<uint4*>(cat_a) = *reinterpret_cast<const uint4*>(out_a);

    float s_scale = rms_a;
    if (!mul_ref_rms) {
        const float tot_ns2 = block_reduce_sum_256(sum_ns2, smem[0]);
        s_scale = rms_a * rsqrtf(tot_ns2 * inv_h + eps);
    }

    const float4 gs0 = __ldg(reinterpret_cast<const float4*>(gs_tanh + stream_off + d0));
    const float4 gs1 = __ldg(reinterpret_cast<const float4*>(gs_tanh + stream_off + d0 + 4));
    const float gs[8] = {gs0.x, gs0.y, gs0.z, gs0.w, gs1.x, gs1.y, gs1.z, gs1.w};

    float m[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fa = __bfloat1622float2(ba[p]);
        const float sh0 = ns[2 * p + 0] * s_scale;
        const float sh1 = ns[2 * p + 1] * s_scale;
        m[2 * p + 0] = fmaf(gs[2 * p + 0], sh0 - fa.x, fa.x);
        m[2 * p + 1] = fmaf(gs[2 * p + 1], sh1 - fa.y, fa.y);
    }

    float* m_dst = mixed_f32 + row_off + stream_off + d0;
    *reinterpret_cast<float4*>(m_dst)     = make_float4(m[0], m[1], m[2], m[3]);
    *reinterpret_cast<float4*>(m_dst + 4) = make_float4(m[4], m[5], m[6], m[7]);
}

// ----------------------------------------------------------------------------
// 2) WorkspaceEntry Finish Kernel (FP32 mixed + BF16 delta + rms_a -> BF16 dX_out)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void loop_workspace_entry_finish_kernel(
    const float*         __restrict__ mixed_f32,   // [T, 8192]
    const __nv_bfloat16* __restrict__ delta_bf16,  // [T, 8192]
    const float*         __restrict__ rms_a_in,    // [T, 4]
    const float*         __restrict__ gm_eff,      // [8192]
    bool delta_rms_match,
    float eps,
    __nv_bfloat16*       __restrict__ x_out        // [T, 8192]
) {
    __shared__ float smem[8];
    const int t   = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int d0  = tid * 8;

    const size_t row_off    = static_cast<size_t>(t) * kLoopStreamWidth;
    const size_t stream_off = static_cast<size_t>(h) * kLoopHiddenSize;

    const uint4 rd = *reinterpret_cast<const uint4*>(delta_bf16 + row_off + stream_off + d0);
    const auto* bd = reinterpret_cast<const __nv_bfloat162*>(&rd);

    float scale = 1.0f;
    if (delta_rms_match) {
        float sum_d2 = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 fd = __bfloat1622float2(bd[p]);
            sum_d2 = fmaf(fd.x, fd.x, fmaf(fd.y, fd.y, sum_d2));
        }
        const float tot_d2 = block_reduce_sum_256(sum_d2, smem);
        const float rms_a  = rms_a_in[static_cast<size_t>(t) * kLoopHcCount + h];
        scale = rms_a * rsqrtf(tot_d2 * (1.0f / static_cast<float>(kLoopHiddenSize)) + eps);
    }

    const float4 m0  = *reinterpret_cast<const float4*>(mixed_f32 + row_off + stream_off + d0);
    const float4 m1  = *reinterpret_cast<const float4*>(mixed_f32 + row_off + stream_off + d0 + 4);
    const float4 gm0 = __ldg(reinterpret_cast<const float4*>(gm_eff + stream_off + d0));
    const float4 gm1 = __ldg(reinterpret_cast<const float4*>(gm_eff + stream_off + d0 + 4));

    const float mv[8]  = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
    const float gmv[8] = {gm0.x, gm0.y, gm0.z, gm0.w, gm1.x, gm1.y, gm1.z, gm1.w};

    __nv_bfloat162 out_v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fd = __bfloat1622float2(bd[p]);
        const float o0 = fmaf(gmv[2 * p + 0], fd.x * scale, mv[2 * p + 0]);
        const float o1 = fmaf(gmv[2 * p + 1], fd.y * scale, mv[2 * p + 1]);
        out_v[p] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<uint4*>(x_out + row_off + stream_off + d0) =
        *reinterpret_cast<const uint4*>(out_v);
}

// ----------------------------------------------------------------------------
// 3) CrossPassMixer Norm Kernel (BF16 s_prev -> BF16 u[T, 8192])
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void loop_mixer_norm_kernel(
    const __nv_bfloat16* __restrict__ s_prev,   // [T, 8192]
    const float*         __restrict__ norm_1p,  // [8192]
    float eps,
    __nv_bfloat16*       __restrict__ u_bf16    // [T, 8192]
) {
    __shared__ float smem[8];
    const int t   = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int d0  = tid * 8;

    const size_t row_off    = static_cast<size_t>(t) * kLoopStreamWidth;
    const size_t stream_off = static_cast<size_t>(h) * kLoopHiddenSize;

    const uint4 rm = *reinterpret_cast<const uint4*>(s_prev + row_off + stream_off + d0);
    const auto* bm = reinterpret_cast<const __nv_bfloat162*>(&rm);

    float sum_m2 = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fm = __bfloat1622float2(bm[p]);
        sum_m2 = fmaf(fm.x, fm.x, fmaf(fm.y, fm.y, sum_m2));
    }
    const float tot_m2    = block_reduce_sum_256(sum_m2, smem);
    const float inv_rms_m = rsqrtf(tot_m2 * (1.0f / static_cast<float>(kLoopHiddenSize)) + eps);

    const float4 nw0 = __ldg(reinterpret_cast<const float4*>(norm_1p + stream_off + d0));
    const float4 nw1 = __ldg(reinterpret_cast<const float4*>(norm_1p + stream_off + d0 + 4));
    const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};

    __nv_bfloat162 out_v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fm = __bfloat1622float2(bm[p]);
        out_v[p] = __floats2bfloat162_rn(
            fm.x * inv_rms_m * nw[2 * p + 0],
            fm.y * inv_rms_m * nw[2 * p + 1]);
    }
    *reinterpret_cast<uint4*>(u_bf16 + row_off + stream_off + d0) =
        *reinterpret_cast<const uint4*>(out_v);
}

// ----------------------------------------------------------------------------
// 4) CrossPassMixer Finish Kernel (in-place BF16 dX_inout += gated delta)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void loop_mixer_finish_kernel(
    __nv_bfloat16*       __restrict__ x_inout,          // [T, 8192]
    const __nv_bfloat16* __restrict__ delta_bf16,       // [T, 8192]
    const float*         __restrict__ one_plus_dkappa,  // [8192]
    const float*         __restrict__ gamma_eff,        // [8192]
    bool delta_rms_match,
    float eps
) {
    __shared__ float smem[2][8];
    const int t   = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int d0  = tid * 8;

    const size_t row_off    = static_cast<size_t>(t) * kLoopStreamWidth;
    const size_t stream_off = static_cast<size_t>(h) * kLoopHiddenSize;

    const uint4 rx = *reinterpret_cast<const uint4*>(x_inout + row_off + stream_off + d0);
    const uint4 rd = *reinterpret_cast<const uint4*>(delta_bf16 + row_off + stream_off + d0);
    const auto* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
    const auto* bd = reinterpret_cast<const __nv_bfloat162*>(&rd);

    float scale = 1.0f;
    if (delta_rms_match) {
        float sum_x2 = 0.0f;
        float sum_d2 = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 fx = __bfloat1622float2(bx[p]);
            const float2 fd = __bfloat1622float2(bd[p]);
            sum_x2 = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sum_x2));
            sum_d2 = fmaf(fd.x, fd.x, fmaf(fd.y, fd.y, sum_d2));
        }
        float tot_x2 = 0.0f, tot_d2 = 0.0f;
        block_reduce_sum2_256(sum_x2, sum_d2, smem, tot_x2, tot_d2);
        const float inv_h = 1.0f / static_cast<float>(kLoopHiddenSize);
        scale = sqrtf(tot_x2 * inv_h + eps) * rsqrtf(tot_d2 * inv_h + eps);
    }

    const float4 dk0 = __ldg(reinterpret_cast<const float4*>(one_plus_dkappa + stream_off + d0));
    const float4 dk1 = __ldg(reinterpret_cast<const float4*>(one_plus_dkappa + stream_off + d0 + 4));
    const float4 gm0 = __ldg(reinterpret_cast<const float4*>(gamma_eff + stream_off + d0));
    const float4 gm1 = __ldg(reinterpret_cast<const float4*>(gamma_eff + stream_off + d0 + 4));

    const float dk[8] = {dk0.x, dk0.y, dk0.z, dk0.w, dk1.x, dk1.y, dk1.z, dk1.w};
    const float gm[8] = {gm0.x, gm0.y, gm0.z, gm0.w, gm1.x, gm1.y, gm1.z, gm1.w};

    __nv_bfloat162 out_v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fx = __bfloat1622float2(bx[p]);
        const float2 fd = __bfloat1622float2(bd[p]);
        const float o0 = fmaf(gm[2 * p + 0], fd.x * scale, dk[2 * p + 0] * fx.x);
        const float o1 = fmaf(gm[2 * p + 1], fd.y * scale, dk[2 * p + 1] * fx.y);
        out_v[p] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<uint4*>(x_inout + row_off + stream_off + d0) =
        *reinterpret_cast<const uint4*>(out_v);
}

// ----------------------------------------------------------------------------
// 5) Optional LoopCD-Hidden Extrapolation Kernel (per-stream [4][2048], BF16 native)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void loop_cd_per_stream_bf16_kernel(
    __nv_bfloat16*       __restrict__ s_final,
    const __nv_bfloat16* __restrict__ s_ref,
    float omega,
    float eps
) {
    __shared__ float smem[2][8];
    const int t   = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int d0  = tid * 8;

    const size_t off = static_cast<size_t>(t) * kLoopStreamWidth +
                       static_cast<size_t>(h) * kLoopHiddenSize + d0;
    const uint4 rm = *reinterpret_cast<const uint4*>(s_final + off);
    const uint4 rr = *reinterpret_cast<const uint4*>(s_ref + off);
    const auto* bm = reinterpret_cast<const __nv_bfloat162*>(&rm);
    const auto* br = reinterpret_cast<const __nv_bfloat162*>(&rr);

    float raw[8];
    float sum_m2 = 0.0f;
    float sum_raw2 = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fm = __bfloat1622float2(bm[p]);
        const float2 fr = __bfloat1622float2(br[p]);
        const float e0 = fmaf(omega, fm.x - fr.x, fm.x);
        const float e1 = fmaf(omega, fm.y - fr.y, fm.y);
        raw[2 * p + 0] = e0;
        raw[2 * p + 1] = e1;
        sum_m2   = fmaf(fm.x, fm.x, fmaf(fm.y, fm.y, sum_m2));
        sum_raw2 = fmaf(e0, e0, fmaf(e1, e1, sum_raw2));
    }

    float tot_m2 = 0.0f, tot_raw2 = 0.0f;
    block_reduce_sum2_256(sum_m2, sum_raw2, smem, tot_m2, tot_raw2);
    const float inv_h = 1.0f / static_cast<float>(kLoopHiddenSize);
    const float scale = sqrtf(tot_m2 * inv_h + eps) * rsqrtf(tot_raw2 * inv_h + eps);

    __nv_bfloat162 out_v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        out_v[p] = __floats2bfloat162_rn(raw[2 * p + 0] * scale, raw[2 * p + 1] * scale);
    }
    *reinterpret_cast<uint4*>(s_final + off) = *reinterpret_cast<const uint4*>(out_v);
}

// ----------------------------------------------------------------------------
// 6a) Small-T (T <= 16) Wide-K Block-Reduce BF16 GEMV
//     1 CTA (256 threads = 8 warps) per output row n, saturates 170 SMs on [128, 16384] & [128, 8192]!
// ----------------------------------------------------------------------------
template <int TILE_M>
__global__ __launch_bounds__(256, 4)
void loop_bf16_gemv_widek_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    __nv_bfloat16*       __restrict__ Y, // [M, N]
    int M, int N, int K
) {
    const int row = static_cast<int>(blockIdx.x);
    const int m0  = static_cast<int>(blockIdx.y) * TILE_M;
    if (row >= N || m0 >= M) return;
    const int nm = min(TILE_M, M - m0);

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    const __nv_bfloat16* wr = W + static_cast<size_t>(row) * K;
    const int k_vec = K >> 3; // 8 BF16 per uint4

    float acc[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    for (int kv = tid; kv < k_vec; kv += 256) {
        const int k_off = kv << 3;
        const uint4 rw = __ldg(reinterpret_cast<const uint4*>(wr + k_off));
        const auto* bw = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 fw[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) fw[p] = __bfloat1622float2(bw[p]);

#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                const uint4 rx = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0 + t) * K + k_off);
                const auto* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 fx = __bfloat1622float2(bx[p]);
                    acc[t] = fmaf(fx.x, fw[p].x, fmaf(fx.y, fw[p].y, acc[t]));
                }
            }
        }
    }

    for (int k_off = (k_vec << 3) + tid; k_off < K; k_off += 256) {
        const float wv = __bfloat162float(__ldg(wr + k_off));
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                acc[t] = fmaf(__bfloat162float(X[static_cast<size_t>(m0 + t) * K + k_off]), wv, acc[t]);
            }
        }
    }

    __shared__ float smem[TILE_M][8];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < nm) {
            float v = warp_reduce_sum(acc[t]);
            if (lane == 0) smem[t][warp] = v;
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                float v = (lane < 8) ? smem[t][lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) {
                    Y[static_cast<size_t>(m0 + t) * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6b) Small-T (T <= 16) Warp-Reduce BF16 GEMV
//     4 warps/CTA (1 warp per output row), coalesced uint2 (4 BF16/lane = 128 BF16/warp/iter ->
//     100% lane utilization on K=128 entry_b / mix_b!).
// ----------------------------------------------------------------------------
template <int TILE_M>
__global__ __launch_bounds__(128, 4)
void loop_bf16_gemv_warp_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    __nv_bfloat16*       __restrict__ Y, // [M, N]
    int M, int N, int K
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int m0   = static_cast<int>(blockIdx.y) * TILE_M;
    if (row >= N || m0 >= M) return;
    const int nm = min(TILE_M, M - m0);

    const __nv_bfloat16* wr = W + static_cast<size_t>(row) * K;
    const bool can_vec4 = ((K & 3) == 0) &&
                          (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 7u) == 0u);
    const int k_vec = can_vec4 ? (K >> 2) : 0; // 4 BF16 per uint2

    float acc[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
        const int k_off = kv << 2;
        const uint2 rw = __ldg(reinterpret_cast<const uint2*>(wr + k_off));
        const auto* bw = reinterpret_cast<const __nv_bfloat162*>(&rw);
        const float2 fw0 = __bfloat1622float2(bw[0]);
        const float2 fw1 = __bfloat1622float2(bw[1]);

#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                const uint2 rx = *reinterpret_cast<const uint2*>(X + static_cast<size_t>(m0 + t) * K + k_off);
                const auto* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
                const float2 fx0 = __bfloat1622float2(bx[0]);
                const float2 fx1 = __bfloat1622float2(bx[1]);
                acc[t] = fmaf(fx0.x, fw0.x, fmaf(fx0.y, fw0.y,
                         fmaf(fx1.x, fw1.x, fmaf(fx1.y, fw1.y, acc[t]))));
            }
        }
    }

    for (int k_off = (k_vec << 2) + lane; k_off < K; k_off += 32) {
        const float wv = __bfloat162float(__ldg(wr + k_off));
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                acc[t] = fmaf(__bfloat162float(X[static_cast<size_t>(m0 + t) * K + k_off]), wv, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < nm) {
            const float v = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                Y[static_cast<size_t>(m0 + t) * N + row] = __float2bfloat16(v);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6c) Large-T (T > 16) Blackwell BF16 Tensor-Core GEMM (`m16n8k16`, BM=16, BN=16, BK=64)
//     100% coalesced 16B loads, 4 split-K warps, 0B register spills!
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4)
void loop_bf16_tc_gemm_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K] (K % 64 == 0, 16B aligned)
    const __nv_bfloat16* __restrict__ W, // [N, K] (16B aligned)
    __nv_bfloat16*       __restrict__ Y, // [M, N]
    int M, int N, int K
) {
    const int n_base = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    if (m_base >= M || n_base >= N) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 split-K warps)
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    __shared__ alignas(16) __nv_bfloat16 sh_a[16][72];
    __shared__ alignas(16) __nv_bfloat16 sh_b[16][72];
    __shared__ float sm_red[4][16][16];

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int lr = tid >> 3;       // 0..15 (16 rows)
    const int lc = (tid & 7) * 8;  // 0, 8, ..., 56 (64 cols via 8 uint4/row)
    const int wk = warp * 16;

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int mr = m_base + lr;
        const int nr = n_base + lr;
        if (mr < M) {
            *reinterpret_cast<uint4*>(&sh_a[lr][lc]) =
                __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(mr) * K + k0 + lc));
        } else {
            *reinterpret_cast<uint4*>(&sh_a[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (nr < N) {
            *reinterpret_cast<uint4*>(&sh_b[lr][lc]) =
                __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(nr) * K + k0 + lc));
        } else {
            *reinterpret_cast<uint4*>(&sh_b[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&sh_a[g    ][wk + t * 2]);
        const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&sh_a[g + 8][wk + t * 2]);
        const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&sh_a[g    ][wk + 8 + t * 2]);
        const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&sh_a[g + 8][wk + 8 + t * 2]);
        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sh_b[g    ][wk + t * 2]);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sh_b[g    ][wk + 8 + t * 2]);
        mma_m16n8k16_f32_bf16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);

        const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sh_b[g + 8][wk + t * 2]);
        const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sh_b[g + 8][wk + 8 + t * 2]);
        mma_m16n8k16_f32_bf16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
        __syncthreads();
    }

    sm_red[warp][g    ][t * 2 + 0]     = d0_0;
    sm_red[warp][g    ][t * 2 + 1]     = d0_1;
    sm_red[warp][g + 8][t * 2 + 0]     = d0_2;
    sm_red[warp][g + 8][t * 2 + 1]     = d0_3;
    sm_red[warp][g    ][8 + t * 2 + 0] = d1_0;
    sm_red[warp][g    ][8 + t * 2 + 1] = d1_1;
    sm_red[warp][g + 8][8 + t * 2 + 0] = d1_2;
    sm_red[warp][g + 8][8 + t * 2 + 1] = d1_3;
    __syncthreads();

    const int rr  = tid >> 3; // 0..15
    const int cc0 = tid & 7;  // 0..7
    const int mr  = m_base + rr;
    if (mr < M) {
        const int nc0 = n_base + cc0;
        const int nc1 = n_base + cc0 + 8;
        const float v0 = (sm_red[0][rr][cc0]     + sm_red[1][rr][cc0])     +
                         (sm_red[2][rr][cc0]     + sm_red[3][rr][cc0]);
        const float v1 = (sm_red[0][rr][cc0 + 8] + sm_red[1][rr][cc0 + 8]) +
                         (sm_red[2][rr][cc0 + 8] + sm_red[3][rr][cc0 + 8]);
        __nv_bfloat16* dst = Y + static_cast<size_t>(mr) * N;
        if (nc0 < N) dst[nc0] = __float2bfloat16(v0);
        if (nc1 < N) dst[nc1] = __float2bfloat16(v1);
    }
}

inline bool loop_env_flag(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return (v[0] != '0');
}

inline bool loop_tc_small_t_enabled() noexcept {
    static const bool enabled = loop_env_flag("OPTC_LOOP_TC_SMALL_T", true);
    return enabled;
}

inline bool loop_mixer_async_enabled() noexcept {
    static const bool enabled = loop_env_flag("OPTC_LOOP_MIXER_ASYNC", true);
    return enabled;
}

static constexpr int kLoopTcSplitKMax = 32;
static constexpr int kLoopTcSmallTMax = 16;

// ----------------------------------------------------------------------------
// 6d) Small-T (2 <= T <= 16) Tall-N Blackwell BF16 Tensor-Core GEMM (`m16n8k16`)
//     A = W[16, 16], B = X[8, 16] (N_TILES=1 for T<=8, N_TILES=2 for 9<=T<=16)
//     Saturates 170 SMs on `entry_b` & `mix_b` ([T, 128] x [8192, 128]^T -> 512 CTAs!), 0B spills!
// ----------------------------------------------------------------------------
template <int N_TILES>
__global__ __launch_bounds__(128, 4)
void loop_bf16_tc_smallk_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K] (K % 64 == 0, 16B aligned)
    const __nv_bfloat16* __restrict__ W, // [N, K] (16B aligned)
    __nv_bfloat16*       __restrict__ Y, // [M, N]
    int M, int N, int K
) {
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES must be 1 or 2");
    const int n_base = static_cast<int>(blockIdx.x) * 16;
    if (n_base >= N) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 split-K warps)
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    union alignas(16) ShSmallK {
        struct {
            __nv_bfloat16 w[16][72];          // 2.3 KB
            __nv_bfloat16 x[8 * N_TILES][72]; // 1.15 / 2.3 KB
        } k;
        float sm[4][16][8 * N_TILES + 1];     // 2.3 / 4.35 KB (0 bank conflicts)
    };
    __shared__ alignas(16) ShSmallK sh;

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int lr = tid >> 3;      // 0..15 (16 rows)
    const int lc = (tid & 7) * 8; // 0, 8, ..., 56 (64 cols via 8 uint4/row)
    const int wk = warp * 16;

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int nr = n_base + lr;
        if (nr < N) {
            *reinterpret_cast<uint4*>(&sh.k.w[lr][lc]) =
                __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(nr) * K + k0 + lc));
        } else {
            *reinterpret_cast<uint4*>(&sh.k.w[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (lr < 8 * N_TILES) {
            if (lr < M) {
                *reinterpret_cast<uint4*>(&sh.k.x[lr][lc]) =
                    __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(lr) * K + k0 + lc));
            } else {
                *reinterpret_cast<uint4*>(&sh.k.x[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g    ][wk + tl * 2]);
        const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][wk + tl * 2]);
        const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g    ][wk + 8 + tl * 2]);
        const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][wk + 8 + tl * 2]);
        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g    ][wk + tl * 2]);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g    ][wk + 8 + tl * 2]);
        mma_m16n8k16_f32_bf16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01);

        if constexpr (N_TILES == 2) {
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][wk + tl * 2]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][wk + 8 + tl * 2]);
            mma_m16n8k16_f32_bf16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11);
        }
        __syncthreads();
    }

    sh.sm[warp][g    ][tl * 2 + 0] = d0[0];
    sh.sm[warp][g    ][tl * 2 + 1] = d0[1];
    sh.sm[warp][g + 8][tl * 2 + 0] = d0[2];
    sh.sm[warp][g + 8][tl * 2 + 1] = d0[3];
    if constexpr (N_TILES == 2) {
        sh.sm[warp][g    ][8 + tl * 2 + 0] = d1[0];
        sh.sm[warp][g    ][8 + tl * 2 + 1] = d1[1];
        sh.sm[warp][g + 8][8 + tl * 2 + 0] = d1[2];
        sh.sm[warp][g + 8][8 + tl * 2 + 1] = d1[3];
    }
    __syncthreads();

    for (int idx = tid; idx < M * 16; idx += 128) {
        const int tok = idx >> 4;
        const int nr  = idx & 15;
        const int col = n_base + nr;
        if (col < N) {
            const float sum = (sh.sm[0][nr][tok] + sh.sm[1][nr][tok]) +
                              (sh.sm[2][nr][tok] + sh.sm[3][nr][tok]);
            Y[static_cast<size_t>(tok) * N + col] = __float2bfloat16(sum);
        }
    }
}

// ----------------------------------------------------------------------------
// 6e) Small-T (2 <= T <= 16) Wide-K Split-K Blackwell BF16 Tensor-Core GEMM (`m16n8k16`)
//     Saturates ALL 170 SMs on `entry_a` ([T, 16384]x[128, 16384]^T) & `mix_a` ([T, 8192]x[128, 8192]^T)!
//     Grid: dim3((N+15)/16, SK=32) = 256 CTAs x 256T (8 warps), 0B spills, 100% deterministic!
// ----------------------------------------------------------------------------
template <int N_TILES>
__global__ __launch_bounds__(256, 3)
void loop_bf16_tc_widek_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,        // [M, K] (K % (256 * SK) == 0, 16B aligned)
    const __nv_bfloat16* __restrict__ W,        // [N, K] (16B aligned)
    float*               __restrict__ partials, // [SK, M, N] FP32
    int M, int N, int K, int SK
) {
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES must be 1 or 2");
    const int n_base = static_cast<int>(blockIdx.x) * 16;
    const int sk     = static_cast<int>(blockIdx.y);
    if (n_base >= N) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int k_per_cta = K / SK;
    const int k_beg     = sk * k_per_cta;
    const int k_end     = k_beg + k_per_cta;

    union alignas(16) ShWideK {
        struct {
            __nv_bfloat16 w[16][256];          // 8 KB
            __nv_bfloat16 x[8 * N_TILES][256]; // 4 / 8 KB
        } k;
        float sm[8][16][8 * N_TILES + 1];      // 4.6 / 8.7 KB
    };
    __shared__ alignas(16) ShWideK sh;

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = k_beg; k0 < k_end; k0 += 256) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int wr  = idx >> 5;
            const int wc  = (idx & 31) * 8;
            const int nr  = n_base + wr;
            if (nr < N) {
                *reinterpret_cast<uint4*>(&sh.k.w[wr][wc]) =
                    __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(nr) * K + k0 + wc));
            } else {
                *reinterpret_cast<uint4*>(&sh.k.w[wr][wc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int pass = 0; pass < N_TILES; ++pass) {
            const int idx   = tid + pass * 256;
            const int x_row = idx >> 5;
            const int x_col = (idx & 31) * 8;
            if (x_row < M) {
                *reinterpret_cast<uint4*>(&sh.k.x[x_row][x_col]) =
                    __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(x_row) * K + k0 + x_col));
            } else {
                *reinterpret_cast<uint4*>(&sh.k.x[x_row][x_col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g    ][kc + tl * 2]);
            const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + tl * 2]);
            const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g    ][kc + 8 + tl * 2]);
            const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + 8 + tl * 2]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g    ][kc + tl * 2]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g    ][kc + 8 + tl * 2]);
            mma_m16n8k16_f32_bf16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01);

            if constexpr (N_TILES == 2) {
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + tl * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + 8 + tl * 2]);
                mma_m16n8k16_f32_bf16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11);
            }
        }
        __syncthreads();
    }

    sh.sm[warp][g    ][tl * 2 + 0] = d0[0];
    sh.sm[warp][g    ][tl * 2 + 1] = d0[1];
    sh.sm[warp][g + 8][tl * 2 + 0] = d0[2];
    sh.sm[warp][g + 8][tl * 2 + 1] = d0[3];
    if constexpr (N_TILES == 2) {
        sh.sm[warp][g    ][8 + tl * 2 + 0] = d1[0];
        sh.sm[warp][g    ][8 + tl * 2 + 1] = d1[1];
        sh.sm[warp][g + 8][8 + tl * 2 + 0] = d1[2];
        sh.sm[warp][g + 8][8 + tl * 2 + 1] = d1[3];
    }
    __syncthreads();

    if (tid < M * 16) {
        const int tok = tid >> 4;
        const int nr  = tid & 15;
        const int col = n_base + nr;
        if (col < N) {
            const float sum = ((sh.sm[0][nr][tok] + sh.sm[1][nr][tok]) +
                               (sh.sm[2][nr][tok] + sh.sm[3][nr][tok])) +
                              ((sh.sm[4][nr][tok] + sh.sm[5][nr][tok]) +
                               (sh.sm[6][nr][tok] + sh.sm[7][nr][tok]));
            partials[(static_cast<size_t>(sk) * M + tok) * N + col] = sum;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void loop_bf16_tc_splitk_reduce_kernel(
    const float*   __restrict__ partials, // [SK, M, N] FP32
    __nv_bfloat16* __restrict__ Y,        // [M, N] BF16
    int M, int N, int SK
) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int tot = M * N;
    if (idx >= tot) return;
    float sum = 0.0f;
    const size_t stride = static_cast<size_t>(tot);
    for (int s = 0; s < SK; ++s) {
        sum += partials[static_cast<size_t>(s) * stride + idx];
    }
    Y[idx] = __float2bfloat16(sum);
}

inline void launch_loop_bf16_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int M, int N, int K, cudaStream_t st,
    float* tc_splitk_buf = nullptr, int tc_splitk_max_elems = 0
) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 15u) == 0u;

    // T > 16: Blackwell BF16 Tensor Core m16n8k16 GEMM (requires K % 64 == 0 and 16B alignment)
    if (M > 16 && (K % 64 == 0) && aligned16) {
        const dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
        loop_bf16_tc_gemm_kernel<<<grid, 128, 0, st>>>(X, W, Y, M, N, K);
        return;
    }

    // Wave G3: Small-T (2 <= M <= 16) Blackwell BF16 Tensor Core (`OPTC_LOOP_TC_SMALL_T=1`)
    if (M >= 2 && M <= kLoopTcSmallTMax && aligned16 && loop_tc_small_t_enabled()) {
        // Wide-K Split-K TC (entry_a / mix_a: N <= 512, K >= 2048; M >= 5 beats 1-launch widek GEMV!)
        if (M >= 5 && N <= 512 && K >= 2048 && (K % 256 == 0) && tc_splitk_buf != nullptr) {
            int sk = K / 256;
            if (sk > kLoopTcSplitKMax) sk = kLoopTcSplitKMax;
            while (sk > 1 && (K % (256 * sk)) != 0) sk >>= 1;
            const size_t need = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
            if (sk >= 1 && need <= static_cast<size_t>(tc_splitk_max_elems)) {
                const dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>(sk));
                if (M <= 8) {
                    loop_bf16_tc_widek_splitk_kernel<1><<<grid, 256, 0, st>>>(X, W, tc_splitk_buf, M, N, K, sk);
                } else {
                    loop_bf16_tc_widek_splitk_kernel<2><<<grid, 256, 0, st>>>(X, W, tc_splitk_buf, M, N, K, sk);
                }
                const int tot = M * N;
                loop_bf16_tc_splitk_reduce_kernel<<<(tot + 255) / 256, 256, 0, st>>>(tc_splitk_buf, Y, M, N, sk);
                return;
            }
        }
        // Tall-N Small-K TC (entry_b / mix_b: N >= 256, K % 64 == 0)
        if (N >= 256 && (K % 64 == 0)) {
            const unsigned bx = static_cast<unsigned>((N + 15) / 16);
            if (M <= 8) {
                loop_bf16_tc_smallk_kernel<1><<<bx, 128, 0, st>>>(X, W, Y, M, N, K);
            } else {
                loop_bf16_tc_smallk_kernel<2><<<bx, 128, 0, st>>>(X, W, Y, M, N, K);
            }
            return;
        }
    }

    // Small-T (or non-multiple-of-64 K fallback): Wide-K block-reduce GEMV when N <= 512 && K >= 2048
    if (N <= 512 && K >= 2048 && (K % 8 == 0) && aligned16) {
        if (M == 1) {
            loop_bf16_gemv_widek_kernel<1><<<dim3(static_cast<unsigned>(N), 1u), 256, 0, st>>>(X, W, Y, M, N, K);
        } else if (M <= 4) {
            loop_bf16_gemv_widek_kernel<4><<<dim3(static_cast<unsigned>(N), 1u), 256, 0, st>>>(X, W, Y, M, N, K);
        } else {
            const unsigned by = static_cast<unsigned>((M + 7) / 8);
            loop_bf16_gemv_widek_kernel<8><<<dim3(static_cast<unsigned>(N), by), 256, 0, st>>>(X, W, Y, M, N, K);
        }
        return;
    }

    // General warp-reduce GEMV (1 warp per output row, coalesced uint2 when K % 4 == 0 and 8B aligned)
    const unsigned bx = static_cast<unsigned>((N + 3) / 4);
    if (M == 1) {
        loop_bf16_gemv_warp_kernel<1><<<dim3(bx, 1u), 128, 0, st>>>(X, W, Y, M, N, K);
    } else if (M <= 4) {
        loop_bf16_gemv_warp_kernel<4><<<dim3(bx, 1u), 128, 0, st>>>(X, W, Y, M, N, K);
    } else {
        const unsigned by = static_cast<unsigned>((M + 7) / 8);
        loop_bf16_gemv_warp_kernel<8><<<dim3(bx, by), 128, 0, st>>>(X, W, Y, M, N, K);
    }
}

} // namespace loop_kernels

// ============================================================================
// optc::LoopAdapter — Weights, Scratch, and CUDA-Graphable Operators
// ============================================================================
class LoopAdapter {
public:
    struct EntryPassWeights {
        const float* gs_tanh = nullptr; // FP32 [8192]
        const float* gm_eff  = nullptr; // FP32 [8192]
    };

    struct MixerPassWeights {
        const float* gamma_eff           = nullptr; // FP32 [8192]
        const float* one_plus_dkappa_eff = nullptr; // FP32 [8192]
    };

    struct MixerLayerWeights {
        int layer_idx = -1;
        const float* norm_1p = nullptr;         // FP32 [8192] (1.0f + norm.weight)
        const __nv_bfloat16* mix_a = nullptr;   // BF16 [mixer_rank, 8192]
        const __nv_bfloat16* mix_b = nullptr;   // BF16 [8192, mixer_rank]
        std::vector<MixerPassWeights> passes;   // [num_passes - 1]
    };

    LoopAdapter() {
        mixer_slot_.fill(-1);
    }

    ~LoopAdapter() {
        release();
    }

    LoopAdapter(const LoopAdapter&) = delete;
    LoopAdapter& operator=(const LoopAdapter&) = delete;

    LoopAdapter(LoopAdapter&& o) noexcept {
        move_from(std::move(o));
    }

    LoopAdapter& operator=(LoopAdapter&& o) noexcept {
        if (this != &o) {
            release();
            move_from(std::move(o));
        }
        return *this;
    }

    void release() noexcept {
        if (d_weights_) {
            cudaFree(d_weights_);
            d_weights_ = nullptr;
        }
        weight_vram_bytes_ = 0;
        free_scratch();
        loaded_ = false;
        cfg_ = LoopConfig{};
        entry_norm_s_1p_ = nullptr;
        entry_norm_a_1p_ = nullptr;
        entry_a_ = nullptr;
        entry_b_ = nullptr;
        entry_passes_.clear();
        mixers_.clear();
        mixer_slot_.fill(-1);
        resolved_dir_.clear();
    }

    void free_scratch() noexcept {
        if (ev_s_prev_ready_) {
            cudaEventDestroy(ev_s_prev_ready_);
            ev_s_prev_ready_ = nullptr;
        }
        if (ev_mixer_done_) {
            cudaEventDestroy(ev_mixer_done_);
            ev_mixer_done_ = nullptr;
        }
        if (d_scratch_) {
            cudaFree(d_scratch_);
            d_scratch_ = nullptr;
        }
        scratch_vram_bytes_ = 0;
        max_T_ = 0;
        tc_splitk_max_elems_ = 0;
        d_anchor_ = nullptr;
        d_s_prev_ = nullptr;
        d_cat_    = nullptr;
        d_mid_    = nullptr;
        d_delta_  = nullptr;
        d_mixed_  = nullptr;
        d_rms_a_  = nullptr;
        d_tc_splitk_ = nullptr;
    }

    // Loads loop adapter from `<loop_dir>/mlx/default_t{2,3}/loop_adapter_mlx.{json,safetensors}`
    // or `<loop_dir>/loop_adapter_mlx.{json,safetensors}`.
    // `requested_depth`: 0 = use sidecar default; 1 = disabled (returns false); >= 2 = exact pass count.
    bool load(const std::string& loop_dir, int requested_depth = 2) {
        release();
        last_error_.clear();

        if (requested_depth == 1) {
            cfg_.num_passes = 1;
            return false;
        }
        if (requested_depth < 0) {
            last_error_ = "LoopAdapter::load: invalid requested_depth=" + std::to_string(requested_depth);
            std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
            return false;
        }

        try {
            const auto bundle = loop_detail::resolve_bundle_dir(std::filesystem::path(loop_dir), requested_depth);
            if (bundle.empty()) {
                last_error_ = "LoopAdapter::load: cannot find loop_adapter_mlx.{json,safetensors} under " + loop_dir;
                std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
                return false;
            }
            const auto js_path = bundle / "loop_adapter_mlx.json";
            const auto st_path = bundle / "loop_adapter_mlx.safetensors";

            std::ifstream jsin(js_path, std::ios::binary);
            if (!jsin) {
                last_error_ = "LoopAdapter::load: cannot open " + js_path.string();
                std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
                return false;
            }
            const std::string js_text((std::istreambuf_iterator<char>(jsin)),
                                      std::istreambuf_iterator<char>());

            LoopConfig c;
            int file_passes = 0;
            std::string parse_err;
            if (!loop_detail::parse_loop_config_json(js_text, c, file_passes, parse_err)) {
                last_error_ = "LoopAdapter::load: " + parse_err + " in " + js_path.string();
                std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
                return false;
            }

            c.num_passes = (requested_depth > 0) ? requested_depth : file_passes;
            if (c.num_passes < 2) {
                cfg_ = c;
                return false;
            }
            if (c.num_passes > file_passes) {
                last_error_ = "LoopAdapter::load: requested depth " + std::to_string(c.num_passes) +
                              " exceeds sidecar num_passes=" + std::to_string(file_passes) +
                              " in " + bundle.string();
                std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
                return false;
            }
            if (c.hc_count != kLoopHcCount || c.hidden_size != kLoopHiddenSize) {
                last_error_ = "LoopAdapter::load: expected hc_count=4, hidden_size=2048, got " +
                              std::to_string(c.hc_count) + "x" + std::to_string(c.hidden_size);
                std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
                return false;
            }
            if (c.core_start < 0 || c.core_start >= c.core_end || c.core_end > kLoopMaxLayers) {
                last_error_ = "LoopAdapter::load: invalid core range [" + std::to_string(c.core_start) +
                              ", " + std::to_string(c.core_end) + ")";
                std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
                return false;
            }
            for (int lid : c.mixer_layers) {
                if (lid < c.core_start || lid >= c.core_end || lid >= kLoopMaxLayers) {
                    last_error_ = "LoopAdapter::load: mixer layer " + std::to_string(lid) +
                                  " outside core [" + std::to_string(c.core_start) + ", " +
                                  std::to_string(c.core_end) + ")";
                    std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
                    return false;
                }
            }

            loop_detail::SafetensorsReader sf(st_path);
            for (const auto& t : sf.entries()) {
                if (t.name.find(".layers.") != std::string::npos) {
                    last_error_ = "LoopAdapter::load: unexpected per-layer LoRA tensor '" + t.name + "'";
                    std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
                    return false;
                }
            }

            // Infer entry_rank and mixer_rank directly from tensor shapes.
            const auto& ea_t = sf.at("workspace_entry.entry_a_t");
            if (ea_t.shape.size() != 2 || ea_t.shape[0] != 2 * kLoopStreamWidth || ea_t.shape[1] <= 0) {
                last_error_ = "LoopAdapter::load: unexpected workspace_entry.entry_a_t shape";
                std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
                return false;
            }
            c.entry_rank = static_cast<int>(ea_t.shape[1]);

            if (!c.mixer_layers.empty()) {
                const auto& ma_t = sf.at("mixer." + std::to_string(c.mixer_layers.front()) + ".mix_a_t");
                if (ma_t.shape.size() != 2 || ma_t.shape[0] != kLoopStreamWidth || ma_t.shape[1] <= 0) {
                    last_error_ = "LoopAdapter::load: unexpected mixer mix_a_t shape";
                    std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
                    return false;
                }
                c.mixer_rank = static_cast<int>(ma_t.shape[1]);
            }

            // Stage all host weight blobs into a single contiguous 256B-aligned VRAM image.
            struct Blob {
                std::vector<uint8_t> bytes;
                uint64_t offset = 0;
                void (*bind)(void* dev_ptr, void* target) = nullptr;
                void* target = nullptr;
            };
            std::vector<Blob> blobs;
            uint64_t total_dev = 0;
            uint64_t bytes_read = 0;

            auto add_f32 = [&](const std::vector<float>& vec, const float** dst_ptr) {
                Blob b;
                b.bytes.resize(vec.size() * sizeof(float));
                std::memcpy(b.bytes.data(), vec.data(), b.bytes.size());
                b.offset = total_dev;
                total_dev = loop_detail::align_up(total_dev + b.bytes.size());
                b.bind = [](void* p, void* t) { *static_cast<const float**>(t) = static_cast<const float*>(p); };
                b.target = dst_ptr;
                blobs.push_back(std::move(b));
            };

            auto add_bf16 = [&](const std::vector<uint16_t>& vec, const __nv_bfloat16** dst_ptr) {
                Blob b;
                b.bytes.resize(vec.size() * sizeof(uint16_t));
                std::memcpy(b.bytes.data(), vec.data(), b.bytes.size());
                b.offset = total_dev;
                total_dev = loop_detail::align_up(total_dev + b.bytes.size());
                b.bind = [](void* p, void* t) {
                    *static_cast<const __nv_bfloat16**>(t) = static_cast<const __nv_bfloat16*>(p);
                };
                b.target = dst_ptr;
                blobs.push_back(std::move(b));
            };

            const int extra_passes = c.num_passes - 1;
            entry_passes_.assign(static_cast<size_t>(extra_passes), EntryPassWeights{});
            mixers_.assign(c.mixer_layers.size(), MixerLayerWeights{});
            mixer_slot_.fill(-1);

            // 1) WorkspaceEntry weights
            {
                auto ns = loop_detail::read_f32_vec(sf, "workspace_entry.norm_s.weight", kLoopStreamWidth, bytes_read);
                for (float& v : ns) v += 1.0f;
                add_f32(ns, &entry_norm_s_1p_);

                auto na = loop_detail::read_f32_vec(sf, "workspace_entry.norm_a.weight", kLoopStreamWidth, bytes_read);
                for (float& v : na) v += 1.0f;
                add_f32(na, &entry_norm_a_1p_);

                auto ea = loop_detail::read_bf16_transposed(
                    sf, "workspace_entry.entry_a_t", 2 * kLoopStreamWidth, c.entry_rank, bytes_read);
                add_bf16(ea, &entry_a_);

                auto eb = loop_detail::read_bf16_transposed(
                    sf, "workspace_entry.entry_b_t", c.entry_rank, kLoopStreamWidth, bytes_read);
                add_bf16(eb, &entry_b_);
            }

            for (int p = 1; p < c.num_passes; ++p) {
                const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
                std::vector<float> gs;
                if (sf.contains(pfx + "gs_tanh")) {
                    gs = loop_detail::read_f32_vec(sf, pfx + "gs_tanh", kLoopStreamWidth, bytes_read);
                } else {
                    gs = loop_detail::read_f32_vec(sf, pfx + "gs", kLoopStreamWidth, bytes_read);
                    for (float& v : gs) v = std::tanh(v);
                }
                add_f32(gs, &entry_passes_[static_cast<size_t>(p - 1)].gs_tanh);

                std::vector<float> gm;
                if (c.delta_rms_match && sf.contains(pfx + "gm_tanh")) {
                    gm = loop_detail::read_f32_vec(sf, pfx + "gm_tanh", kLoopStreamWidth, bytes_read);
                } else if (sf.contains(pfx + "gm")) {
                    gm = loop_detail::read_f32_vec(sf, pfx + "gm", kLoopStreamWidth, bytes_read);
                    if (c.delta_rms_match && !c.sushi_compat) {
                        for (float& v : gm) v = std::tanh(v);
                    }
                } else {
                    gm = loop_detail::read_f32_vec(sf, pfx + "gm_tanh", kLoopStreamWidth, bytes_read);
                }
                add_f32(gm, &entry_passes_[static_cast<size_t>(p - 1)].gm_eff);
            }

            // 2) CrossPassMixer weights
            for (size_t mi = 0; mi < c.mixer_layers.size(); ++mi) {
                const int lid = c.mixer_layers[mi];
                mixer_slot_[static_cast<size_t>(lid)] = static_cast<int>(mi);
                MixerLayerWeights& m = mixers_[mi];
                m.layer_idx = lid;
                m.passes.assign(static_cast<size_t>(extra_passes), MixerPassWeights{});

                const std::string mpfx = "mixer." + std::to_string(lid) + ".";
                auto nw = loop_detail::read_f32_vec(sf, mpfx + "norm.weight", kLoopStreamWidth, bytes_read);
                for (float& v : nw) v += 1.0f;
                add_f32(nw, &m.norm_1p);

                auto ma = loop_detail::read_bf16_transposed(
                    sf, mpfx + "mix_a_t", kLoopStreamWidth, c.mixer_rank, bytes_read);
                add_bf16(ma, &m.mix_a);

                auto mb = loop_detail::read_bf16_transposed(
                    sf, mpfx + "mix_b_t", c.mixer_rank, kLoopStreamWidth, bytes_read);
                add_bf16(mb, &m.mix_b);

                for (int p = 1; p < c.num_passes; ++p) {
                    const std::string ppfx =
                        "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";

                    std::vector<float> gamma;
                    if (c.delta_rms_match && sf.contains(ppfx + "gamma_tanh")) {
                        gamma = loop_detail::read_f32_vec(sf, ppfx + "gamma_tanh", kLoopStreamWidth, bytes_read);
                    } else if (sf.contains(ppfx + "gamma")) {
                        gamma = loop_detail::read_f32_vec(sf, ppfx + "gamma", kLoopStreamWidth, bytes_read);
                        if (c.delta_rms_match && !c.sushi_compat) {
                            for (float& v : gamma) v = std::tanh(v);
                        }
                    } else {
                        gamma = loop_detail::read_f32_vec(sf, ppfx + "gamma_tanh", kLoopStreamWidth, bytes_read);
                    }
                    add_f32(gamma, &m.passes[static_cast<size_t>(p - 1)].gamma_eff);

                    std::vector<float> dk;
                    if (c.delta_rms_match && sf.contains(ppfx + "one_plus_dkappa_tanh")) {
                        dk = loop_detail::read_f32_vec(
                            sf, ppfx + "one_plus_dkappa_tanh", kLoopStreamWidth, bytes_read);
                    } else if (sf.contains(ppfx + "one_plus_dkappa")) {
                        dk = loop_detail::read_f32_vec(
                            sf, ppfx + "one_plus_dkappa", kLoopStreamWidth, bytes_read);
                        if (c.delta_rms_match && !c.sushi_compat) {
                            for (float& v : dk) v = 1.0f + std::tanh(v - 1.0f);
                        }
                    } else {
                        dk = loop_detail::read_f32_vec(
                            sf, ppfx + "one_plus_dkappa_tanh", kLoopStreamWidth, bytes_read);
                    }
                    add_f32(dk, &m.passes[static_cast<size_t>(p - 1)].one_plus_dkappa_eff);
                }
            }

            // Single contiguous H2D upload
            std::vector<uint8_t> host_image(static_cast<size_t>(total_dev), 0u);
            for (const auto& b : blobs) {
                std::memcpy(host_image.data() + b.offset, b.bytes.data(), b.bytes.size());
            }
            OPTC_LOOP_CK(cudaMalloc(&d_weights_, static_cast<size_t>(total_dev)));
            OPTC_LOOP_CK(cudaMemcpy(d_weights_, host_image.data(), host_image.size(), cudaMemcpyHostToDevice));
            weight_vram_bytes_ = static_cast<size_t>(total_dev);

            auto* base = static_cast<uint8_t*>(d_weights_);
            for (const auto& b : blobs) {
                b.bind(base + b.offset, b.target);
            }

            cfg_ = std::move(c);
            resolved_dir_ = bundle.string();
            loaded_ = true;
            return true;
        } catch (const std::exception& ex) {
            release();
            last_error_ = ex.what();
            std::fprintf(stderr, "[LoopAdapter] %s\n", last_error_.c_str());
            return false;
        }
    }

    // Allocates contiguous 256B-aligned GPU scratch for up to `max_T` tokens:
    //   d_anchor [max_T, 8192] BF16, d_s_prev [max_T, 8192] BF16,
    //   d_cat [max_T, 16384] BF16, d_mid [max_T, max_rank] BF16,
    //   d_delta [max_T, 8192] BF16, d_mixed [max_T, 8192] FP32, d_rms_a [max_T, 4] FP32.
    void allocate_scratch(int max_T) {
        free_scratch();
        if (max_T <= 0) return;

        const int max_rank = std::max(std::max(cfg_.entry_rank, cfg_.mixer_rank), 128);
        const uint64_t t64 = static_cast<uint64_t>(max_T);

        const uint64_t sz_anchor = t64 * kLoopStreamWidth * sizeof(__nv_bfloat16);
        const uint64_t sz_s_prev = t64 * kLoopStreamWidth * sizeof(__nv_bfloat16);
        const uint64_t sz_cat    = t64 * (2ULL * kLoopStreamWidth) * sizeof(__nv_bfloat16);
        const uint64_t sz_mid    = t64 * static_cast<uint64_t>(max_rank) * sizeof(__nv_bfloat16);
        const uint64_t sz_delta  = t64 * kLoopStreamWidth * sizeof(__nv_bfloat16);
        const uint64_t sz_mixed  = t64 * kLoopStreamWidth * sizeof(float);
        const uint64_t sz_rms_a  = t64 * kLoopHcCount * sizeof(float);

        const int sk_T = std::min(max_T, loop_kernels::kLoopTcSmallTMax);
        const int sk_elems = loop_kernels::kLoopTcSplitKMax * sk_T * max_rank;
        const uint64_t sz_tc_sk  = static_cast<uint64_t>(sk_elems) * sizeof(float);

        uint64_t off = 0;
        const uint64_t off_anchor = off; off = loop_detail::align_up(off + sz_anchor);
        const uint64_t off_s_prev = off; off = loop_detail::align_up(off + sz_s_prev);
        const uint64_t off_cat    = off; off = loop_detail::align_up(off + sz_cat);
        const uint64_t off_mid    = off; off = loop_detail::align_up(off + sz_mid);
        const uint64_t off_delta  = off; off = loop_detail::align_up(off + sz_delta);
        const uint64_t off_mixed  = off; off = loop_detail::align_up(off + sz_mixed);
        const uint64_t off_rms_a  = off; off = loop_detail::align_up(off + sz_rms_a);
        const uint64_t off_tc_sk  = off; off = loop_detail::align_up(off + sz_tc_sk);

        OPTC_LOOP_CK(cudaMalloc(&d_scratch_, static_cast<size_t>(off)));
        auto* base = static_cast<uint8_t*>(d_scratch_);
        d_anchor_    = reinterpret_cast<__nv_bfloat16*>(base + off_anchor);
        d_s_prev_    = reinterpret_cast<__nv_bfloat16*>(base + off_s_prev);
        d_cat_       = reinterpret_cast<__nv_bfloat16*>(base + off_cat);
        d_mid_       = reinterpret_cast<__nv_bfloat16*>(base + off_mid);
        d_delta_     = reinterpret_cast<__nv_bfloat16*>(base + off_delta);
        d_mixed_     = reinterpret_cast<float*>(base + off_mixed);
        d_rms_a_     = reinterpret_cast<float*>(base + off_rms_a);
        d_tc_splitk_ = reinterpret_cast<float*>(base + off_tc_sk);
        tc_splitk_max_elems_ = sk_elems;

        OPTC_LOOP_CK(cudaEventCreateWithFlags(&ev_s_prev_ready_, cudaEventDisableTiming));
        OPTC_LOOP_CK(cudaEventCreateWithFlags(&ev_mixer_done_, cudaEventDisableTiming));

        scratch_vram_bytes_ = static_cast<size_t>(off);
        max_T_ = max_T;
    }

    bool loaded() const noexcept { return loaded_; }
    bool enabled() const noexcept { return loaded_ && cfg_.num_passes >= 2; }
    const LoopConfig& config() const noexcept { return cfg_; }
    int num_passes() const noexcept { return loaded_ ? cfg_.num_passes : 1; }
    int core_start() const noexcept { return cfg_.core_start; }
    int core_end() const noexcept { return cfg_.core_end; }
    int max_scratch_tokens() const noexcept { return max_T_; }
    size_t weight_vram_bytes() const noexcept { return weight_vram_bytes_; }
    size_t scratch_vram_bytes() const noexcept { return scratch_vram_bytes_; }
    const std::string& last_error() const noexcept { return last_error_; }
    const std::string& resolved_dir() const noexcept { return resolved_dir_; }

    const __nv_bfloat16* d_anchor() const noexcept { return d_anchor_; }
    const __nv_bfloat16* d_s_prev() const noexcept { return d_s_prev_; }

    bool is_mixer_layer(int li) const noexcept {
        if (!loaded_ || li < 0 || li >= kLoopMaxLayers) return false;
        return mixer_slot_[static_cast<size_t>(li)] >= 0;
    }

    void save_anchor(const __nv_bfloat16* dX, int T, cudaStream_t st) {
        if (T <= 0) return;
        check_scratch(T);
        const size_t bytes = static_cast<size_t>(T) * kLoopStreamWidth * sizeof(__nv_bfloat16);
        OPTC_LOOP_CK(cudaMemcpyAsync(d_anchor_, dX, bytes, cudaMemcpyDeviceToDevice, st));
    }

    void save_s_prev(const __nv_bfloat16* dX, int T, cudaStream_t st) {
        if (T <= 0) return;
        check_scratch(T);
        const size_t bytes = static_cast<size_t>(T) * kLoopStreamWidth * sizeof(__nv_bfloat16);
        OPTC_LOOP_CK(cudaMemcpyAsync(d_s_prev_, dX, bytes, cudaMemcpyDeviceToDevice, st));
        if (ev_s_prev_ready_) {
            OPTC_LOOP_CK(cudaEventRecord(ev_s_prev_ready_, st));
        }
    }

    // Applies WorkspaceEntry using internal saved `d_anchor_` and `d_s_prev_`, writing BF16 `dX`.
    void apply_workspace_entry(__nv_bfloat16* dX, int pass_idx, int T, cudaStream_t st) {
        apply_workspace_entry(dX, d_anchor_, d_s_prev_, pass_idx, T, st);
    }

    // Explicit-buffer overload: applies WorkspaceEntry from arbitrary BF16 `d_anchor` and `d_s_prev`.
    void apply_workspace_entry(__nv_bfloat16* dX_out, const __nv_bfloat16* d_anchor,
                               const __nv_bfloat16* d_s_prev, int pass_idx, int T, cudaStream_t st) {
        if (T <= 0) return;
        check_ready(pass_idx, T);
        const EntryPassWeights& pw = entry_passes_[static_cast<size_t>(pass_idx - 1)];
        const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(kLoopHcCount));

        loop_kernels::loop_workspace_entry_prep_kernel<<<grid, loop_kernels::kBlockThreads, 0, st>>>(
            d_anchor, d_s_prev, entry_norm_s_1p_, entry_norm_a_1p_, pw.gs_tanh,
            cfg_.mul_ref_rms, cfg_.eps, d_cat_, d_mixed_, d_rms_a_);

        loop_kernels::launch_loop_bf16_linear(
            d_cat_, entry_a_, d_mid_, T, cfg_.entry_rank, 2 * kLoopStreamWidth, st,
            d_tc_splitk_, tc_splitk_max_elems_);
        loop_kernels::launch_loop_bf16_linear(
            d_mid_, entry_b_, d_delta_, T, kLoopStreamWidth, cfg_.entry_rank, st,
            d_tc_splitk_, tc_splitk_max_elems_);

        loop_kernels::loop_workspace_entry_finish_kernel<<<grid, loop_kernels::kBlockThreads, 0, st>>>(
            d_mixed_, d_delta_, d_rms_a_, pw.gm_eff, cfg_.delta_rms_match, cfg_.eps, dX_out);
    }

    // Wave G3 Async CrossPassMixer Stage 1: precomputes `d_delta = mix_b(mix_a(norm(d_s_prev)))` on `st_aux`,
    // 100% independent of `dX_inout`, and records `ev_mixer_done_` on `st_aux`!
    void launch_mixer_precompute_async(int li, int pass_idx, int T, cudaStream_t st_aux, bool wait_s_prev = false) {
        launch_mixer_precompute_async(d_s_prev_, li, pass_idx, T, st_aux, wait_s_prev);
    }

    void launch_mixer_precompute_async(const __nv_bfloat16* d_s_prev, int li, int pass_idx, int T,
                                       cudaStream_t st_aux, bool wait_s_prev = false) {
        if (T <= 0) return;
        check_ready(pass_idx, T);
        if (li < 0 || li >= kLoopMaxLayers || mixer_slot_[static_cast<size_t>(li)] < 0) {
            throw std::out_of_range("LoopAdapter: layer " + std::to_string(li) + " has no CrossPassMixer");
        }
        if (wait_s_prev && ev_s_prev_ready_) {
            OPTC_LOOP_CK(cudaStreamWaitEvent(st_aux, ev_s_prev_ready_, 0));
        }
        const MixerLayerWeights& m = mixers_[static_cast<size_t>(mixer_slot_[static_cast<size_t>(li)])];
        const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(kLoopHcCount));

        loop_kernels::loop_mixer_norm_kernel<<<grid, loop_kernels::kBlockThreads, 0, st_aux>>>(
            d_s_prev, m.norm_1p, cfg_.eps, d_cat_);
        loop_kernels::launch_loop_bf16_linear(
            d_cat_, m.mix_a, d_mid_, T, cfg_.mixer_rank, kLoopStreamWidth, st_aux,
            d_tc_splitk_, tc_splitk_max_elems_);
        loop_kernels::launch_loop_bf16_linear(
            d_mid_, m.mix_b, d_delta_, T, kLoopStreamWidth, cfg_.mixer_rank, st_aux,
            d_tc_splitk_, tc_splitk_max_elems_);

        if (ev_mixer_done_) {
            OPTC_LOOP_CK(cudaEventRecord(ev_mixer_done_, st_aux));
        }
    }

    // Wave G3 Async CrossPassMixer Stage 2: waits on `ev_mixer_done_` (if `wait_precompute`) and applies
    // `loop_mixer_finish_kernel` on `st_main` to update `dX_inout` in-place!
    void launch_mixer_finish(__nv_bfloat16* dX_inout, int li, int pass_idx, int T,
                             cudaStream_t st_main, bool wait_precompute = true) {
        if (T <= 0) return;
        check_ready(pass_idx, T);
        if (li < 0 || li >= kLoopMaxLayers || mixer_slot_[static_cast<size_t>(li)] < 0) {
            throw std::out_of_range("LoopAdapter: layer " + std::to_string(li) + " has no CrossPassMixer");
        }
        if (wait_precompute && ev_mixer_done_) {
            OPTC_LOOP_CK(cudaStreamWaitEvent(st_main, ev_mixer_done_, 0));
        }
        const MixerLayerWeights& m = mixers_[static_cast<size_t>(mixer_slot_[static_cast<size_t>(li)])];
        const MixerPassWeights& pw = m.passes[static_cast<size_t>(pass_idx - 1)];
        const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(kLoopHcCount));

        loop_kernels::loop_mixer_finish_kernel<<<grid, loop_kernels::kBlockThreads, 0, st_main>>>(
            dX_inout, d_delta_, pw.one_plus_dkappa_eff, pw.gamma_eff, cfg_.delta_rms_match, cfg_.eps);
    }

    // Applies CrossPassMixer at layer `li` using internal saved `d_s_prev_`, updating BF16 `dX` in-place.
    void apply_cross_pass_mixer(__nv_bfloat16* dX, int li, int pass_idx, int T, cudaStream_t st) {
        apply_cross_pass_mixer(dX, d_s_prev_, li, pass_idx, T, st);
    }

    // Explicit-buffer overload: applies CrossPassMixer using arbitrary BF16 `d_s_prev`.
    void apply_cross_pass_mixer(__nv_bfloat16* dX_inout, const __nv_bfloat16* d_s_prev,
                                int li, int pass_idx, int T, cudaStream_t st) {
        if (T <= 0) return;
        check_ready(pass_idx, T);
        if (li < 0 || li >= kLoopMaxLayers || mixer_slot_[static_cast<size_t>(li)] < 0) {
            throw std::out_of_range("LoopAdapter: layer " + std::to_string(li) + " has no CrossPassMixer");
        }
        const MixerLayerWeights& m = mixers_[static_cast<size_t>(mixer_slot_[static_cast<size_t>(li)])];
        const MixerPassWeights& pw = m.passes[static_cast<size_t>(pass_idx - 1)];
        const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(kLoopHcCount));

        loop_kernels::loop_mixer_norm_kernel<<<grid, loop_kernels::kBlockThreads, 0, st>>>(
            d_s_prev, m.norm_1p, cfg_.eps, d_cat_);

        loop_kernels::launch_loop_bf16_linear(
            d_cat_, m.mix_a, d_mid_, T, cfg_.mixer_rank, kLoopStreamWidth, st,
            d_tc_splitk_, tc_splitk_max_elems_);
        loop_kernels::launch_loop_bf16_linear(
            d_mid_, m.mix_b, d_delta_, T, kLoopStreamWidth, cfg_.mixer_rank, st,
            d_tc_splitk_, tc_splitk_max_elems_);

        loop_kernels::loop_mixer_finish_kernel<<<grid, loop_kernels::kBlockThreads, 0, st>>>(
            dX_inout, d_delta_, pw.one_plus_dkappa_eff, pw.gamma_eff, cfg_.delta_rms_match, cfg_.eps);
    }

    // Optional LoopCD-Hidden per-stream extrapolation (no-op when omega == 0.0f).
    void apply_loop_cd(__nv_bfloat16* dX_inout, const __nv_bfloat16* d_ref, int T, cudaStream_t st) const {
        if (T <= 0 || cfg_.loop_cd_omega == 0.0f) return;
        const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(kLoopHcCount));
        loop_kernels::loop_cd_per_stream_bf16_kernel<<<grid, loop_kernels::kBlockThreads, 0, st>>>(
            dX_inout, d_ref, cfg_.loop_cd_omega, cfg_.eps);
    }

private:
    void check_scratch(int T) const {
        if (!d_scratch_ || T > max_T_) {
            throw std::runtime_error("LoopAdapter: T=" + std::to_string(T) +
                                     " exceeds allocated scratch max_T=" + std::to_string(max_T_));
        }
    }

    void check_ready(int pass_idx, int T) const {
        if (!loaded_) {
            throw std::runtime_error("LoopAdapter: adapter not loaded");
        }
        if (pass_idx < 1 || pass_idx >= cfg_.num_passes) {
            throw std::out_of_range("LoopAdapter: pass_idx=" + std::to_string(pass_idx) +
                                    " out of range [1, " + std::to_string(cfg_.num_passes - 1) + "]");
        }
        check_scratch(T);
    }

    void move_from(LoopAdapter&& o) noexcept {
        loaded_             = o.loaded_;
        cfg_                = std::move(o.cfg_);
        d_weights_          = o.d_weights_;
        weight_vram_bytes_  = o.weight_vram_bytes_;
        entry_norm_s_1p_    = o.entry_norm_s_1p_;
        entry_norm_a_1p_    = o.entry_norm_a_1p_;
        entry_a_            = o.entry_a_;
        entry_b_            = o.entry_b_;
        entry_passes_       = std::move(o.entry_passes_);
        mixers_             = std::move(o.mixers_);
        mixer_slot_         = o.mixer_slot_;
        d_scratch_          = o.d_scratch_;
        scratch_vram_bytes_ = o.scratch_vram_bytes_;
        max_T_              = o.max_T_;
        d_anchor_           = o.d_anchor_;
        d_s_prev_           = o.d_s_prev_;
        d_cat_              = o.d_cat_;
        d_mid_              = o.d_mid_;
        d_delta_            = o.d_delta_;
        d_mixed_            = o.d_mixed_;
        d_rms_a_            = o.d_rms_a_;
        d_tc_splitk_        = o.d_tc_splitk_;
        tc_splitk_max_elems_ = o.tc_splitk_max_elems_;
        ev_s_prev_ready_    = o.ev_s_prev_ready_;
        ev_mixer_done_      = o.ev_mixer_done_;
        last_error_         = std::move(o.last_error_);
        resolved_dir_       = std::move(o.resolved_dir_);

        o.loaded_             = false;
        o.d_weights_          = nullptr;
        o.weight_vram_bytes_  = 0;
        o.d_scratch_          = nullptr;
        o.scratch_vram_bytes_ = 0;
        o.max_T_              = 0;
        o.d_anchor_           = nullptr;
        o.d_s_prev_           = nullptr;
        o.d_cat_              = nullptr;
        o.d_mid_              = nullptr;
        o.d_delta_            = nullptr;
        o.d_mixed_            = nullptr;
        o.d_rms_a_            = nullptr;
        o.d_tc_splitk_        = nullptr;
        o.tc_splitk_max_elems_ = 0;
        o.ev_s_prev_ready_    = nullptr;
        o.ev_mixer_done_      = nullptr;
        o.mixer_slot_.fill(-1);
    }

    bool loaded_ = false;
    LoopConfig cfg_;

    // Single contiguous device weight buffer
    void* d_weights_ = nullptr;
    size_t weight_vram_bytes_ = 0;
    const float* entry_norm_s_1p_ = nullptr;
    const float* entry_norm_a_1p_ = nullptr;
    const __nv_bfloat16* entry_a_ = nullptr; // [entry_rank, 16384]
    const __nv_bfloat16* entry_b_ = nullptr; // [8192, entry_rank]
    std::vector<EntryPassWeights> entry_passes_;
    std::vector<MixerLayerWeights> mixers_;
    std::array<int, kLoopMaxLayers> mixer_slot_{};

    // Single contiguous device scratch buffer
    void* d_scratch_ = nullptr;
    size_t scratch_vram_bytes_ = 0;
    int max_T_ = 0;
    __nv_bfloat16* d_anchor_ = nullptr; // [max_T, 8192]
    __nv_bfloat16* d_s_prev_ = nullptr; // [max_T, 8192]
    __nv_bfloat16* d_cat_    = nullptr; // [max_T, 16384]
    __nv_bfloat16* d_mid_    = nullptr; // [max_T, max_rank]
    __nv_bfloat16* d_delta_  = nullptr; // [max_T, 8192]
    float*         d_mixed_  = nullptr; // [max_T, 8192]
    float*         d_rms_a_  = nullptr; // [max_T, 4]
    float*         d_tc_splitk_ = nullptr; // [32 * min(max_T, 16) * max_rank] FP32
    int            tc_splitk_max_elems_ = 0;
    cudaEvent_t    ev_s_prev_ready_ = nullptr;
    cudaEvent_t    ev_mixer_done_   = nullptr;

    std::string last_error_;
    std::string resolved_dir_;
};

#undef OPTC_LOOP_CK

} // namespace optc
