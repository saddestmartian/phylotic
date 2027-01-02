#pragma once
// Heterogeneous 3-Tier Mega-MoE Residency & Streaming Subsystem (`include/optc/tiered_moe_cache.hpp`)
//
// Enables frontier-scale MoE layers (e.g., 512E / 700B+ MXFP4 models) on single-GPU consumer
// workstations by coordinating three memory tiers with strict parity guarantees:
//
//   - Tier 0 (VRAM Hot-Expert Pool):
//       Fixed-slot GPU VRAM pool partitioned across layers, driven by a per-conversation
//       exponentially-decayed Zipf frequency tracker, with:
//         * Verify-time race-free async bit-exact H2D slot swap on a dedicated copy stream
//           (zero decode critical-path stall, zero D2H bounce, Tier-1 source pinning)
//         * Prompt-buffer VRAM lending (`lend_slots_for_prefill` / `reclaim_lent_slots`)
//           that borrows tail hot-expert slots during long prefill and reclaims them with
//           0 B VRAM leak on decode/reset/yield.
//   - Tier 1 (Pinned Host RAM Cold Experts + Dual Execution Strategy):
//       4 KiB-aligned pinned host RAM backing cold experts with refcounted slot pinning
//       (preventing eviction of active DMA / CPU-compute / async-swap source slabs) and
//       switchable execution:
//         * `CPU_SIMULTANEOUS_AVX2`: persistent low-latency worker pool executing vectorized
//           AVX2+FMA (`pshufb` E2M1 LUT) MXFP4 GEMV directly in RAM overlapped with GPU-hot
//           (`<= 5e-5` FP32 / `cos >= 0.9999999` / `TVD=0` parity vs `--use_fast_math` GPU)
//         * `PCIE_ASYNC_STREAM`: pipelined async H2D streaming of cold experts into a
//           double-buffered GPU cold-scratch ring overlapped with GPU-hot compute
//           (strict `0-ULP` FP32 & BF16 parity vs All-VRAM GPU reference)
//         * `HYBRID_SPLIT`: dynamically splits cold experts across CPU-AVX2 and PCIe-H2D.
//   - Tier 2 (IOCP/DMA Async NVMe Expert Paging):
//       Sector-aligned (`4096 B`) binary expert pack (`OPMEv001`, FNV-1a-64 verified via
//       `optc::fnv1a_64`) using thread-safe Win32 unbuffered `FILE_FLAG_NO_BUFFERING |
//       FILE_FLAG_OVERLAPPED` + IOCP async batch prefetch with `CancelIoEx` error drain
//       (plus POSIX `pread` `EINTR`-safe fallback) for ultra-cold experts beyond RAM.
//   - Opt-In Predictive Cold-Expert Skip Hook (`MicroSkipPolicy`):
//       Strictly OFF by default (`enabled = false` -> 100% exact). Exposes clean
//       weight-ratio / cumulative-mass / `min_keep_k` / `cold_only` rules plus an optional
//       pluggable per-layer error predictor callback.

#include "optc/mxfp4_format.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#  define OPTC_TMOE_X86_64 1
#  if defined(_MSC_VER)
#    include <intrin.h>
#    include <immintrin.h>
#  else
#    include <cpuid.h>
#    include <immintrin.h>
#  endif
#else
#  define OPTC_TMOE_X86_64 0
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace optc::tiered_moe {

// ============================================================================
// 0. Checked Arithmetic Helpers (Overflow-Safe Header & Allocator Validation)
// ============================================================================
inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max)() / a) return false;
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > (std::numeric_limits<uint64_t>::max)() - a) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > (std::numeric_limits<size_t>::max)() / a) return false;
    out = a * b;
    return true;
}

// ============================================================================
// 0b. M5 Feature Gates & Host Memory Introspection
// ============================================================================
inline bool parse_m5_env_flag(const char* env_name, bool default_val) noexcept {
    const char* v = std::getenv(env_name);
    if (!v || !*v) return default_val;
    std::string s(v);
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return default_val;
    const size_t last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    if (s == "1" || s == "true"  || s == "on"  || s == "yes") return true;
    return default_val;
}

// Gate Fix 1 (Chunked Pinned Tier-1 RAM Pool): default ON (=1), =0 exact legacy monolithic fallback.
inline bool m5_chunked_pin_enabled() noexcept {
    return parse_m5_env_flag("OPTC_M5_CHUNKED_PIN", true);
}

// Gate Fix 2 (Lossless 2-Tier VRAM<->RAM Bidirectional Zipf Swap): default ON (=1), =0 exact legacy fallback.
inline bool m5_2tier_zipf_enabled() noexcept {
    return parse_m5_env_flag("OPTC_M5_2TIER_ZIPF", true);
}

// Gate Lever #1a (Round-Robin Per-Layer Pinned Tier-1 + Warm-Victim Pinned Placement): default ON (=1), =0 rollback.
inline bool m5_round_robin_pin_enabled() noexcept {
    return parse_m5_env_flag("OPTC_M5_ROUND_ROBIN_PIN", true);
}

// Gate Lever #1b (Parallel AVX2 Pinned Bounce Buffer for Pageable Tier-1 Slabs): default ON (=1), =0 rollback.
inline bool m5_avx2_bounce_enabled() noexcept {
    return parse_m5_env_flag("OPTC_M5_AVX2_BOUNCE", true);
}

// Gate Lever #2 (Prefill-Tracked Bulk Zipf Promotion): default ON (=1), =0 rollback.
inline bool m5_prefill_zipf_enabled() noexcept {
    return parse_m5_env_flag("OPTC_M5_PREFILL_ZIPF", true);
}

// Gate Lever #3 (Zero-Copy Mapped Generation Flag Poll + Deferred Unpin Ring): default ON (=1), =0 rollback.
inline bool m5_mapped_poll_enabled() noexcept {
    return parse_m5_env_flag("OPTC_M5_MAPPED_POLL", true);
}

// Optional override for prefill-end max Zipf promotions per layer (`OPTC_M5_PREFILL_ZIPF_MAX_SWAPS`).
inline int m5_prefill_zipf_max_swaps_override(int default_max) noexcept {
    const char* v = std::getenv("OPTC_M5_PREFILL_ZIPF_MAX_SWAPS");
    if (!v || !*v) return default_max;
    char* endp = nullptr;
    const long long val = std::strtoll(v, &endp, 10);
    if (endp == v || (endp && *endp != '\0') || val < 0) return default_max;
    return static_cast<int>((std::min)(val, 1024LL));
}

// Optional pinned budget override in MiB (`OPTC_M5_PINNED_BUDGET_MB`). Returns -1 if unset/invalid.
inline int64_t m5_pinned_budget_mb_override() noexcept {
    const char* v = std::getenv("OPTC_M5_PINNED_BUDGET_MB");
    if (!v || !*v) return -1;
    char* endp = nullptr;
    const long long val = std::strtoll(v, &endp, 10);
    if (endp == v || (endp && *endp != '\0') || val < 0) return -1;
    return static_cast<int64_t>(val);
}

// Target chunk size in bytes for chunked Tier-1 allocation (`OPTC_M5_CHUNK_MB`, default 256 MiB).
inline size_t m5_chunk_bytes_config() noexcept {
    constexpr size_t kDefaultChunkBytes = 256ULL << 20;
    const char* v = std::getenv("OPTC_M5_CHUNK_MB");
    if (!v || !*v) return kDefaultChunkBytes;
    char* endp = nullptr;
    const long long mb = std::strtoll(v, &endp, 10);
    if (endp == v || (endp && *endp != '\0') || mb <= 0) return kDefaultChunkBytes;
    const long long clamped = (std::max)(1LL, (std::min)(mb, 2048LL));
    return static_cast<size_t>(clamped) << 20;
}

inline bool query_host_memory_bytes(uint64_t& total_phys, uint64_t& avail_phys) noexcept {
    total_phys = 0ULL;
    avail_phys = 0ULL;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return false;
    total_phys = static_cast<uint64_t>(ms.ullTotalPhys);
    avail_phys = static_cast<uint64_t>(ms.ullAvailPhys);
    return total_phys > 0ULL;
#else
    const long pages   = ::sysconf(_SC_PHYS_PAGES);
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page_sz <= 0) return false;
    total_phys = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
    const long av_pages = ::sysconf(_SC_AVPHYS_PAGES);
    avail_phys = (av_pages > 0)
        ? (static_cast<uint64_t>(av_pages) * static_cast<uint64_t>(page_sz))
        : (total_phys / 2ULL);
    return true;
#endif
}

// ============================================================================
// 1. Geometry, Contiguous 4 KiB-Aligned Expert Slab Layout & Capacity Math
// ============================================================================
enum class MoeActivationKind : uint8_t {
    SWIGLU          = 0, // 3 matrices: gate [I, H], up [I, H], down [H, I]
    CLAMPED_RELU_SQ = 1, // 2 matrices: up [I, H], down [H, I]
};

enum class SlabQuantKind : uint8_t {
    MXFP4_G32 = 0, // Native Blackwell MXFP4 (E2M1 group-32 UE8M0, 4.25 bpw)
    EXL3_MUL1 = 1, // ExLlamaV3 mul1 (0x83DCD12D, had_k=128, had_n=128) trellis + suh/svh (1.0..8.0 bpw)
    EXL3_MCG  = 2, // ExLlamaV3 mcg  (0xCBAC1FED, had_k=128, had_n=128) trellis + suh/svh (1.0..8.0 bpw)
};

inline constexpr bool is_supported_exl3_bits_x2(int bits_x2) noexcept {
    switch (bits_x2) {
        case 2: case 3: case 4: case 5: case 6: case 7: case 8:
        case 10: case 12: case 14: case 16:
            return true;
        default:
            return false;
    }
}

inline constexpr uint64_t exl3_trellis_bytes_u64(uint64_t K, uint64_t N, int bits_x2) noexcept {
    return (K >> 4) * (N >> 4) * static_cast<uint64_t>(8 * bits_x2) * 2ULL;
}

enum class ColdExecutionStrategy : uint8_t {
    CPU_SIMULTANEOUS_AVX2 = 0, // Multi-threaded AVX2+FMA CPU GEMV overlapped with GPU-hot
    PCIE_ASYNC_STREAM     = 1, // Pipelined async PCIe H2D to GPU scratch + GPU GEMV (0-ULP)
    HYBRID_SPLIT          = 2, // Split cold experts across CPU-AVX2 and PCIe-H2D
};

inline const char* cold_strategy_name(ColdExecutionStrategy s) noexcept {
    switch (s) {
        case ColdExecutionStrategy::CPU_SIMULTANEOUS_AVX2: return "cpu_simultaneous_avx2";
        case ColdExecutionStrategy::PCIE_ASYNC_STREAM:     return "pcie_async_stream";
        case ColdExecutionStrategy::HYBRID_SPLIT:          return "hybrid_split";
    }
    return "unknown";
}

struct TieredMoeShape {
    int num_layers         = 1;
    int num_experts        = 512;
    int top_k              = 8;
    int hidden_dim         = 4096; // H (multiple of 32 for MXFP4, multiple of 128 for EXL3)
    int inter_dim          = 1024; // I (multiple of 32 for MXFP4, multiple of 128 for EXL3)
    MoeActivationKind act  = MoeActivationKind::SWIGLU;
    float clamp_scale      = 16.0f;
    SlabQuantKind quant_kind = SlabQuantKind::MXFP4_G32;
    int exl3_bits_x2       = 0;    // Required when quant_kind == EXL3_MUL1 (e.g. 4 = 2.0 bpw)

    bool valid() const noexcept {
        if (num_layers <= 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts ||
            hidden_dim <= 0 || inter_dim <= 0 ||
            (act != MoeActivationKind::SWIGLU && act != MoeActivationKind::CLAMPED_RELU_SQ)) {
            return false;
        }
        if (quant_kind == SlabQuantKind::MXFP4_G32) {
            return (hidden_dim % 32) == 0 && (inter_dim % 32) == 0 && exl3_bits_x2 == 0;
        }
        if (quant_kind == SlabQuantKind::EXL3_MUL1 || quant_kind == SlabQuantKind::EXL3_MCG) {
            return (hidden_dim % 128) == 0 && (inter_dim % 128) == 0 &&
                   is_supported_exl3_bits_x2(exl3_bits_x2);
        }
        return false;
    }

    uint64_t params_per_expert() const noexcept {
        const uint64_t h = static_cast<uint64_t>(hidden_dim);
        const uint64_t i = static_cast<uint64_t>(inter_dim);
        return (act == MoeActivationKind::SWIGLU) ? (3ULL * h * i) : (2ULL * h * i);
    }

    uint64_t total_moe_params() const noexcept {
        return static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(num_experts) * params_per_expert();
    }
};

struct ExpertSlotLayout {
    static constexpr uint64_t kSubAlign  = 256ULL;
    static constexpr uint64_t kSlabAlign = 4096ULL; // Sector-aligned for Win32 direct NVMe IOCP

    SlabQuantKind quant_kind = SlabQuantKind::MXFP4_G32;
    int           exl3_bits_x2 = 0;

    // MXFP4_G32 offsets/sizes (when quant_kind == MXFP4_G32)
    uint64_t gate_q4_off   = 0;
    uint64_t gate_q4_bytes = 0;
    uint64_t gate_sc_off   = 0;
    uint64_t gate_sc_bytes = 0;

    uint64_t up_q4_off     = 0;
    uint64_t up_q4_bytes   = 0;
    uint64_t up_sc_off     = 0;
    uint64_t up_sc_bytes   = 0;

    uint64_t down_q4_off   = 0;
    uint64_t down_q4_bytes = 0;
    uint64_t down_sc_off   = 0;
    uint64_t down_sc_bytes = 0;

    // EXL3_MUL1 offsets/sizes (when quant_kind == EXL3_MUL1)
    uint64_t gate_trellis_off   = 0;
    uint64_t gate_trellis_bytes = 0;
    uint64_t gate_suh_off       = 0;
    uint64_t gate_svh_off       = 0;

    uint64_t up_trellis_off     = 0;
    uint64_t up_trellis_bytes   = 0;
    uint64_t up_suh_off         = 0;
    uint64_t up_svh_off         = 0;

    uint64_t down_trellis_off   = 0;
    uint64_t down_trellis_bytes = 0;
    uint64_t down_suh_off       = 0;
    uint64_t down_svh_off       = 0;

    uint64_t slab_bytes    = 0;

    static constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept {
        return (v + (a - 1ULL)) & ~(a - 1ULL);
    }

    static ExpertSlotLayout compute(const TieredMoeShape& s) {
        if (!s.valid()) {
            throw std::invalid_argument("TieredMoeShape: invalid dimensions or top_k");
        }
        ExpertSlotLayout l{};
        l.quant_kind   = s.quant_kind;
        l.exl3_bits_x2 = s.exl3_bits_x2;
        uint64_t cur = 0;
        const size_t H = static_cast<size_t>(s.hidden_dim);
        const size_t I = static_cast<size_t>(s.inter_dim);

        if (s.quant_kind == SlabQuantKind::MXFP4_G32) {
            if (s.act == MoeActivationKind::SWIGLU) {
                l.gate_q4_off   = cur;
                l.gate_q4_bytes = optc::mxfp4_q4_bytes(I, H);
                cur = align_up(cur + l.gate_q4_bytes, kSubAlign);

                l.gate_sc_off   = cur;
                l.gate_sc_bytes = optc::mxfp4_scale_bytes(I, H);
                cur = align_up(cur + l.gate_sc_bytes, kSubAlign);
            }

            l.up_q4_off   = cur;
            l.up_q4_bytes = optc::mxfp4_q4_bytes(I, H);
            cur = align_up(cur + l.up_q4_bytes, kSubAlign);

            l.up_sc_off   = cur;
            l.up_sc_bytes = optc::mxfp4_scale_bytes(I, H);
            cur = align_up(cur + l.up_sc_bytes, kSubAlign);

            l.down_q4_off   = cur;
            l.down_q4_bytes = optc::mxfp4_q4_bytes(H, I);
            cur = align_up(cur + l.down_q4_bytes, kSubAlign);

            l.down_sc_off   = cur;
            l.down_sc_bytes = optc::mxfp4_scale_bytes(H, I);
            cur = align_up(cur + l.down_sc_bytes, kSubAlign);
        } else {
            const uint64_t h_f16 = static_cast<uint64_t>(H) * 2ULL;
            const uint64_t i_f16 = static_cast<uint64_t>(I) * 2ULL;
            if (s.act == MoeActivationKind::SWIGLU) {
                l.gate_trellis_off   = cur;
                l.gate_trellis_bytes = exl3_trellis_bytes_u64(H, I, s.exl3_bits_x2);
                cur = align_up(cur + l.gate_trellis_bytes, kSubAlign);

                l.gate_suh_off = cur;
                cur = align_up(cur + h_f16, kSubAlign);

                l.gate_svh_off = cur;
                cur = align_up(cur + i_f16, kSubAlign);
            }

            l.up_trellis_off   = cur;
            l.up_trellis_bytes = exl3_trellis_bytes_u64(H, I, s.exl3_bits_x2);
            cur = align_up(cur + l.up_trellis_bytes, kSubAlign);

            l.up_suh_off = cur;
            cur = align_up(cur + h_f16, kSubAlign);

            l.up_svh_off = cur;
            cur = align_up(cur + i_f16, kSubAlign);

            l.down_trellis_off   = cur;
            l.down_trellis_bytes = exl3_trellis_bytes_u64(I, H, s.exl3_bits_x2);
            cur = align_up(cur + l.down_trellis_bytes, kSubAlign);

            l.down_suh_off = cur;
            cur = align_up(cur + i_f16, kSubAlign);

            l.down_svh_off = cur;
            cur = align_up(cur + h_f16, kSubAlign);
        }

        l.slab_bytes = align_up(cur, kSlabAlign);
        return l;
    }

    uint64_t total_model_bytes(const TieredMoeShape& s) const noexcept {
        uint64_t le = 0, tot = 0;
        if (!checked_mul_u64(static_cast<uint64_t>(s.num_layers), static_cast<uint64_t>(s.num_experts), le)) {
            return 0ULL;
        }
        if (!checked_mul_u64(le, slab_bytes, tot)) return 0ULL;
        return tot;
    }
};

// Aligned host allocation helpers (4 KiB aligned for direct NVMe IOCP & AVX2 loads)
inline void* aligned_alloc_4k(size_t bytes) noexcept {
    if (bytes == 0 || bytes > ((std::numeric_limits<size_t>::max)() - 4095ULL)) return nullptr;
    const size_t aligned = (bytes + 4095ULL) & ~4095ULL;
#ifdef _WIN32
    return _aligned_malloc(aligned, 4096ULL);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096ULL, aligned) != 0) return nullptr;
    return p;
#endif
}

inline void aligned_free_4k(void* p) noexcept {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// ============================================================================
// 2. Opt-In Predictive Cold-Expert Skip Hook (`MicroSkipPolicy`, Default OFF!)
// ============================================================================
struct MicroSkipConfig {
    bool  enabled             = false; // STRICT DEFAULT OFF -> 100% TVD=0 exact!
    float min_weight_ratio    = 0.0f;  // Skip if w_k < min_weight_ratio * max(w)
    float cumulative_mass_cap = 1.0f;  // Keep top experts until cum_w >= cap * total_w
    float max_pred_error      = 0.0f;  // Skip if predictor error <= max_pred_error (when predictor set)
    int   min_keep_k          = 8;     // Minimum experts guaranteed kept
    bool  cold_only           = true;  // Only skip non-VRAM (cold) experts; hot GPU experts stay active
};

// Optional pluggable per-layer error predictor callback:
// Given `(layer, expert_id, router_weight, is_hot)`, returns estimated normalized residual error
// if this expert is skipped (smaller = safer to skip).
using MicroErrorPredictorFn = std::function<float(int layer, int expert_id, float router_weight, bool is_hot)>;

class MicroSkipPolicy {
public:
    MicroSkipPolicy() = default;
    explicit MicroSkipPolicy(const MicroSkipConfig& cfg, MicroErrorPredictorFn pred = nullptr)
        : cfg_(cfg), predictor_(std::move(pred)) {}

    void set_config(const MicroSkipConfig& cfg) noexcept { cfg_ = cfg; }
    const MicroSkipConfig& config() const noexcept { return cfg_; }
    void set_predictor(MicroErrorPredictorFn pred) { predictor_ = std::move(pred); }

    // Populates `out_keep_mask[k]` (1 = execute, 0 = skip) for `k in [0, K)`.
    // Returns number of skipped experts (always 0 when `!cfg_.enabled`).
    int evaluate(
        int layer,
        const int32_t* expert_ids,
        const float* router_wts,
        const uint8_t* is_hot_flags,
        int K,
        uint8_t* out_keep_mask
    ) const {
        if (K <= 0 || out_keep_mask == nullptr) return 0;
        for (int k = 0; k < K; ++k) out_keep_mask[k] = 1u;
        if (!cfg_.enabled) {
            return 0; // Fast path: zero skips, strict TVD=0!
        }

        const int min_keep = (std::max)(1, (std::min)(K, cfg_.min_keep_k));
        if (min_keep >= K) {
            return 0;
        }

        std::array<int, 64> order{};
        std::vector<int> dyn_order;
        int* ord = order.data();
        if (K > 64) {
            dyn_order.resize(static_cast<size_t>(K));
            ord = dyn_order.data();
        }
        for (int k = 0; k < K; ++k) ord[k] = k;
        std::sort(ord, ord + K, [&](int a, int b) {
            const float wa = router_wts ? router_wts[a] : 1.0f;
            const float wb = router_wts ? router_wts[b] : 1.0f;
            if (wa != wb) return wa > wb;
            return a < b;
        });

        float total_w = 0.0f;
        float max_w   = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float w = (router_wts && router_wts[k] > 0.0f) ? router_wts[k] : 0.0f;
            total_w += w;
            if (w > max_w) max_w = w;
        }

        float cum_w = 0.0f;
        int kept = 0;
        int skipped = 0;
        for (int rank = 0; rank < K; ++rank) {
            const int k = ord[rank];
            const float w = (router_wts && router_wts[k] > 0.0f) ? router_wts[k] : 0.0f;
            const bool is_hot = (is_hot_flags != nullptr) ? (is_hot_flags[k] != 0u) : false;

            const bool must_keep = (kept < min_keep) || (cfg_.cold_only && is_hot);
            bool want_skip = false;
            if (!must_keep) {
                if (cfg_.min_weight_ratio > 0.0f && max_w > 0.0f && w < cfg_.min_weight_ratio * max_w) {
                    want_skip = true;
                }
                if (cfg_.cumulative_mass_cap < 1.0f && total_w > 0.0f &&
                    cum_w >= cfg_.cumulative_mass_cap * total_w) {
                    want_skip = true;
                }
                if (predictor_ && cfg_.max_pred_error > 0.0f) {
                    const float err = predictor_(layer, expert_ids[k], w, is_hot);
                    if (err <= cfg_.max_pred_error) {
                        want_skip = true;
                    }
                }
            }

            if (want_skip) {
                out_keep_mask[k] = 0u;
                ++skipped;
            } else {
                out_keep_mask[k] = 1u;
                ++kept;
                cum_w += w;
            }
        }
        return skipped;
    }

private:
    MicroSkipConfig       cfg_{};
    MicroErrorPredictorFn predictor_{};
};

// ============================================================================
// 3. Per-Conversation Zipf Hot-Expert Frequency Tracker & Eviction Policy
// ============================================================================
struct SwapProposal {
    int   layer       = 0;
    int   promote_id  = -1; // Cold expert to promote into Tier 0 VRAM
    int   evict_id    = -1; // Current resident victim expert
    int   vram_slot   = -1; // Victim's physical VRAM slot index
    float promote_ema = 0.0f;
    float evict_ema   = 0.0f;
};

class ZipfExpertTracker {
public:
    ZipfExpertTracker() = default;

    void init(int num_layers, int num_experts, float decay_alpha = 0.985f) {
        num_layers_  = num_layers;
        num_experts_ = num_experts;
        decay_alpha_ = (std::max)(0.5f, (std::min)(0.9999f, decay_alpha));
        const size_t total = static_cast<size_t>(num_layers_) * static_cast<size_t>(num_experts_);
        ema_scores_.assign(total, 0.0f);
        hit_counts_.assign(total, 0ULL);
        last_step_.assign(total, 0ULL);
        promoted_step_.assign(total, 0ULL);
        layer_step_.assign(static_cast<size_t>(num_layers_), 0ULL);
    }

    // Reset per-conversation frequencies cleanly (zero memory reallocation)
    void reset_conversation(float prior_weight = 0.0f) noexcept {
        std::fill(ema_scores_.begin(), ema_scores_.end(), prior_weight);
        std::fill(hit_counts_.begin(), hit_counts_.end(), 0ULL);
        std::fill(last_step_.begin(), last_step_.end(), 0ULL);
        std::fill(promoted_step_.begin(), promoted_step_.end(), 0ULL);
        std::fill(layer_step_.begin(), layer_step_.end(), 0ULL);
    }

    void record_promoted(int layer, int expert_id) noexcept {
        if (layer < 0 || layer >= num_layers_ || expert_id < 0 || expert_id >= num_experts_) return;
        const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(num_experts_) +
                           static_cast<size_t>(expert_id);
        promoted_step_[idx] = layer_step_[static_cast<size_t>(layer)];
    }

    void record_access(int layer, const int32_t* expert_ids, int count, const float* weights = nullptr) noexcept {
        if (layer < 0 || layer >= num_layers_ || expert_ids == nullptr || count <= 0) return;
        const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(num_experts_);
        const uint64_t step = ++layer_step_[static_cast<size_t>(layer)];

        // Lazy global decay every 16 steps to keep O(K) amortized cost per token!
        if ((step & 15ULL) == 0ULL) {
            const float factor = std::pow(decay_alpha_, 16.0f);
            for (int e = 0; e < num_experts_; ++e) {
                ema_scores_[base + static_cast<size_t>(e)] *= factor;
            }
        }

        for (int i = 0; i < count; ++i) {
            const int e = expert_ids[i];
            if (e < 0 || e >= num_experts_) continue;
            const size_t idx = base + static_cast<size_t>(e);
            const float boost = (weights != nullptr && weights[i] > 0.0f) ? (0.5f + weights[i]) : 1.0f;
            ema_scores_[idx] += boost;
            hit_counts_[idx] += 1ULL;
            last_step_[idx]   = step;
        }
    }

    float score(int layer, int expert_id) const noexcept {
        if (layer < 0 || layer >= num_layers_ || expert_id < 0 || expert_id >= num_experts_) return 0.0f;
        return ema_scores_[static_cast<size_t>(layer) * static_cast<size_t>(num_experts_) + static_cast<size_t>(expert_id)];
    }

    uint64_t hits(int layer, int expert_id) const noexcept {
        if (layer < 0 || layer >= num_layers_ || expert_id < 0 || expert_id >= num_experts_) return 0ULL;
        return hit_counts_[static_cast<size_t>(layer) * static_cast<size_t>(num_experts_) + static_cast<size_t>(expert_id)];
    }

    uint64_t last_step(int layer, int expert_id) const noexcept {
        if (layer < 0 || layer >= num_layers_ || expert_id < 0 || expert_id >= num_experts_) return 0ULL;
        return last_step_[static_cast<size_t>(layer) * static_cast<size_t>(num_experts_) + static_cast<size_t>(expert_id)];
    }

    // Select up to `max_swaps` non-thrashing verify-time swap candidates for `layer`.
    std::vector<SwapProposal> select_verify_swaps(
        int layer,
        const int32_t* expert_to_slot,
        const int32_t* slot_to_expert,
        const uint8_t* slot_locked,
        int active_slots,
        const uint8_t* tier1_available,
        int max_swaps,
        float hysteresis_ratio = 1.25f,
        float min_promote_score = 1.5f,
        uint64_t min_residency_steps = 4ULL
    ) const {
        std::vector<SwapProposal> out;
        if (layer < 0 || layer >= num_layers_ || active_slots <= 0 || max_swaps <= 0) return out;
        const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(num_experts_);
        const uint64_t cur_step = layer_step_[static_cast<size_t>(layer)];

        struct Cand { int id; float sc; uint64_t last; int slot; };
        std::vector<Cand> cold_cands;
        std::vector<Cand> hot_victims;
        cold_cands.reserve(32);
        hot_victims.reserve(static_cast<size_t>(active_slots));

        for (int e = 0; e < num_experts_; ++e) {
            if (expert_to_slot[e] >= 0) continue;
            if (tier1_available != nullptr && tier1_available[e] == 0u) continue;
            const float sc = ema_scores_[base + static_cast<size_t>(e)];
            if (sc >= min_promote_score) {
                cold_cands.push_back(Cand{e, sc, last_step_[base + static_cast<size_t>(e)], -1});
            }
        }
        if (cold_cands.empty()) return out;

        for (int s = 0; s < active_slots; ++s) {
            if (slot_locked != nullptr && slot_locked[s] != 0u) continue;
            const int ev = slot_to_expert[s];
            if (ev >= 0 && ev < num_experts_ && min_residency_steps > 0ULL) {
                const uint64_t pstep = promoted_step_[base + static_cast<size_t>(ev)];
                if (pstep > 0ULL && cur_step >= pstep && (cur_step - pstep) < min_residency_steps) {
                    continue; // Residency cooldown: protect recently promoted expert from immediate thrash
                }
            }
            const float sc = (ev >= 0 && ev < num_experts_) ? ema_scores_[base + static_cast<size_t>(ev)] : -1.0f;
            const uint64_t ls = (ev >= 0 && ev < num_experts_) ? last_step_[base + static_cast<size_t>(ev)] : 0ULL;
            hot_victims.push_back(Cand{ev, sc, ls, s});
        }
        if (hot_victims.empty()) return out;

        std::sort(cold_cands.begin(), cold_cands.end(), [](const Cand& a, const Cand& b) {
            if (a.sc != b.sc) return a.sc > b.sc;
            if (a.last != b.last) return a.last > b.last;
            return a.id < b.id;
        });
        std::sort(hot_victims.begin(), hot_victims.end(), [](const Cand& a, const Cand& b) {
            if (a.sc != b.sc) return a.sc < b.sc;
            if (a.last != b.last) return a.last < b.last;
            return a.slot < b.slot;
        });

        const size_t limit = (std::min)({static_cast<size_t>(max_swaps), cold_cands.size(), hot_victims.size()});
        for (size_t i = 0; i < limit; ++i) {
            const Cand& c = cold_cands[i];
            const Cand& v = hot_victims[i];
            const bool empty_slot = (v.id < 0);
            const float thresh = empty_slot ? 0.0f : (std::max)(v.sc * hysteresis_ratio, v.sc + 0.5f);
            if (c.sc > thresh) {
                SwapProposal p{};
                p.layer       = layer;
                p.promote_id  = c.id;
                p.evict_id    = v.id;
                p.vram_slot   = v.slot;
                p.promote_ema = c.sc;
                p.evict_ema   = empty_slot ? 0.0f : v.sc;
                out.push_back(p);
            } else {
                break;
            }
        }
        return out;
    }

private:
    int                   num_layers_  = 0;
    int                   num_experts_ = 0;
    float                 decay_alpha_ = 0.985f;
    std::vector<float>    ema_scores_;
    std::vector<uint64_t> hit_counts_;
    std::vector<uint64_t> last_step_;
    std::vector<uint64_t> promoted_step_;
    std::vector<uint64_t> layer_step_;
};

// ============================================================================
// 4. Persistent Low-Latency CPU Worker Pool + AVX2/FMA MXFP4 Cold GEMV Executor
// ============================================================================
inline bool cpu_supports_avx2_fma() noexcept {
#if OPTC_TMOE_X86_64
    static const bool supported = []() -> bool {
        int regs[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
        __cpuidex(regs, 1, 0);
        const bool has_fma   = (regs[2] & (1 << 12)) != 0;
        const bool has_osxsv = (regs[2] & (1 << 27)) != 0;
        if (!has_fma || !has_osxsv) return false;
        const unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
        __cpuidex(regs, 7, 0);
        return (regs[1] & (1 << 5)) != 0;
#else
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
        const bool has_fma   = (ecx & (1u << 12)) != 0;
        const bool has_osxsv = (ecx & (1u << 27)) != 0;
        if (!has_fma || !has_osxsv) return false;
        unsigned int xcr_lo = 0, xcr_hi = 0;
        asm volatile("xgetbv" : "=a"(xcr_lo), "=d"(xcr_hi) : "c"(0));
        if ((xcr_lo & 0x6u) != 0x6u) return false;
        if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
        return (ebx & (1u << 5)) != 0;
#endif
    }();
    return supported;
#else
    return false;
#endif
}

// Persistent exception-safe worker thread pool with brief spin-before-park
class CpuWorkerPool {
public:
    explicit CpuWorkerPool(int num_threads = 0) {
        if (num_threads <= 0) {
            const unsigned hc = std::thread::hardware_concurrency();
            // Cap default worker count at 12 to keep threads on high-clock P-cores and saturate
            // dual-channel DDR5 without hybrid E-core straggler tails or barrier ring-bus contention.
            num_threads = (hc > 12u) ? 12 : (hc > 0u ? static_cast<int>(hc) : 4);
        }
        num_threads_ = (std::max)(1, num_threads);
        if (num_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(num_threads_ - 1));
            for (int t = 1; t < num_threads_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~CpuWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++generation_;
            generation_atomic_.store(generation_, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    CpuWorkerPool(const CpuWorkerPool&) = delete;
    CpuWorkerPool& operator=(const CpuWorkerPool&) = delete;

    int num_threads() const noexcept { return num_threads_; }

    // Execute `fn(tid, active_threads)` across `min(num_threads_, max_workers)` threads (including caller).
    // Exception-safe: captures any worker or caller exception, ALWAYS drains `pending_ == 0`
    // via RAII guard before unwinding stack variables, then rethrows the first captured exception.
    template <typename Fn>
    void parallel_for_threads(int max_workers, Fn&& fn) {
        const int active = (std::max)(1, (std::min)(num_threads_, max_workers));
        if (active == 1 || num_threads_ == 1) {
            fn(0, 1);
            return;
        }
        std::function<void(int, int)> task_fn = [&](int tid, int nt) { fn(tid, nt); };
        {
            std::lock_guard<std::mutex> exc_lk(exc_mu_);
            first_exc_ = nullptr;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_         = &task_fn;
            active_workers_ = active;
            pending_.store(num_threads_ - 1, std::memory_order_release);
            ++generation_;
            generation_atomic_.store(generation_, std::memory_order_release);
        }
        cv_.notify_all();

        struct PendingDrainGuard {
            std::atomic<int>& pending;
            ~PendingDrainGuard() noexcept {
                while (pending.load(std::memory_order_acquire) != 0) {
#if OPTC_TMOE_X86_64
                    _mm_pause();
#else
                    std::this_thread::yield();
#endif
                }
            }
        } drain_guard{pending_};

        try {
            fn(0, active);
        } catch (...) {
            capture_exception(std::current_exception());
        }

        // Explicitly wait before inspecting `first_exc_` (guard also guarantees drain on any exit)
        while (pending_.load(std::memory_order_acquire) != 0) {
#if OPTC_TMOE_X86_64
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }

        std::exception_ptr ep = nullptr;
        {
            std::lock_guard<std::mutex> exc_lk(exc_mu_);
            ep = first_exc_;
            first_exc_ = nullptr;
        }
        if (ep) {
            std::rethrow_exception(ep);
        }
    }

    // Dynamic atomic work-stealing over `[0, total_items)` in `chunk_size` blocks.
    // Eliminates straggler tails on hybrid P-core + E-core CPUs!
    template <typename Fn>
    void parallel_for_dynamic(int total_items, int chunk_size, Fn&& fn) {
        if (total_items <= 0) return;
        const int cs = (std::max)(1, chunk_size);
        const int num_chunks = (total_items + cs - 1) / cs;
        if (num_chunks <= 1 || num_threads_ == 1) {
            fn(0, total_items);
            return;
        }
        std::atomic<int> cursor{0};
        parallel_for_threads(num_chunks, [&](int /*tid*/, int /*nt*/) {
            for (;;) {
                const int beg = cursor.fetch_add(cs, std::memory_order_relaxed);
                if (beg >= total_items) break;
                const int end = (std::min)(total_items, beg + cs);
                fn(beg, end);
            }
        });
    }

private:
    void capture_exception(std::exception_ptr ep) noexcept {
        std::lock_guard<std::mutex> lk(exc_mu_);
        if (!first_exc_) first_exc_ = std::move(ep);
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            std::function<void(int, int)>* fn = nullptr;
            int active = 0;
            {
                for (int sp = 0; sp < 4096; ++sp) {
                    if (generation_atomic_.load(std::memory_order_acquire) != seen_gen) break;
#if OPTC_TMOE_X86_64
                    _mm_pause();
#endif
                }
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
                if (stop_) return;
                seen_gen = generation_;
                fn       = cur_fn_;
                active   = active_workers_;
            }
            if (tid < active && fn != nullptr) {
                try {
                    (*fn)(tid, active);
                } catch (...) {
                    capture_exception(std::current_exception());
                }
            }
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }

    int                            num_threads_ = 1;
    std::vector<std::thread>       workers_;
    std::mutex                     mu_;
    std::condition_variable        cv_;
    bool                           stop_ = false;
    uint64_t                       generation_ = 0;
    std::atomic<uint64_t>          generation_atomic_{0};
    int                            active_workers_ = 1;
    std::atomic<int>               pending_{0};
    std::function<void(int, int)>* cur_fn_ = nullptr;
    std::mutex                     exc_mu_;
    std::exception_ptr             first_exc_ = nullptr;
};

#if OPTC_TMOE_X86_64
#if !defined(_MSC_VER)
__attribute__((target("avx2")))
#endif
inline void copy_slab_avx2_nt(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    // 4x-unrolled non-temporal AVX2 copy (128 B/iter) for 32-byte aligned pinned staging destinations.
    // Avoids destination RFO (saves 33% DDR5 traffic) and avoids polluting CPU L3 with DMA bounce buffers.
    size_t off = 0;
    if (((reinterpret_cast<uintptr_t>(dst) & 31ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(src) & 31ULL) == 0ULL)) {
        const size_t n128 = bytes & ~static_cast<size_t>(127ULL);
        for (; off < n128; off += 128) {
            const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + off + 0));
            const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + off + 32));
            const __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + off + 64));
            const __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + off + 96));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 0),  v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 32), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 64), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 96), v3);
        }
        _mm_sfence();
    }
    if (off < bytes) {
        std::memcpy(dst + off, src + off, bytes - off);
    }
}
#endif

// Multi-threaded AVX2 non-temporal copy from pageable host RAM into a pinned DMA staging buffer.
// Saturates dual-channel DDR5 (~50+ GB/s) on 3.5+ MiB expert slabs while keeping small slabs single-threaded.
inline void parallel_copy_to_pinned_avx2(
    CpuWorkerPool& pool,
    void*          dst_pinned,
    const void*    src,
    size_t         bytes
) {
    if (bytes == 0 || dst_pinned == nullptr || src == nullptr) return;
    uint8_t* dst_b = static_cast<uint8_t*>(dst_pinned);
    const uint8_t* src_b = static_cast<const uint8_t*>(src);
    const bool use_avx2 = cpu_supports_avx2_fma();

    constexpr size_t kMinChunkBytes = 256ULL << 10;
    const int max_workers = (bytes >= 2ULL * kMinChunkBytes)
        ? static_cast<int>((std::min)(static_cast<size_t>(pool.num_threads()), bytes / kMinChunkBytes))
        : 1;

    auto copy_range = [&](size_t beg, size_t len) noexcept {
#if OPTC_TMOE_X86_64
        if (use_avx2) {
            copy_slab_avx2_nt(dst_b + beg, src_b + beg, len);
            return;
        }
#endif
        std::memcpy(dst_b + beg, src_b + beg, len);
    };

    if (max_workers <= 1) {
        copy_range(0, bytes);
        return;
    }

    const size_t total_pages = (bytes + 4095ULL) / 4096ULL;
    pool.parallel_for_threads(max_workers, [&](int tid, int nt) {
        const size_t p_beg = (total_pages * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
        const size_t p_end = (total_pages * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
        const size_t b_beg = (std::min)(bytes, p_beg * 4096ULL);
        const size_t b_end = (std::min)(bytes, p_end * 4096ULL);
        if (b_end > b_beg) {
            copy_range(b_beg, b_end - b_beg);
        }
    });
}

// High-throughput CPU MXFP4 (`E2M1` g32 `UE8M0`) GEMV Executor:
//   - Scalar exact reference path (100% portable C++20)
//   - AVX2 + FMA fast path using 16-byte `pshufb` E2M1x2-int8 LUT (exact half-integer representation!)
//     multiplying block sum by `0.5f * ue8m0_to_f32(sc)` once per 32 elements!
class CpuColdMxfp4Executor {
public:
    explicit CpuColdMxfp4Executor(int num_threads = 0, bool allow_avx2 = true)
        : pool_(num_threads),
          use_avx2_(allow_avx2 && cpu_supports_avx2_fma()) {}

    bool using_avx2() const noexcept { return use_avx2_; }
    int  num_threads() const noexcept { return pool_.num_threads(); }
    CpuWorkerPool& pool() noexcept { return pool_; }

    static inline float dot_row_scalar(
        const uint8_t* w_q4_row,
        const uint8_t* w_sc_row,
        const float*   x_f32,
        int K
    ) noexcept {
        const int n_g32 = K >> 5;
        float acc = 0.0f;
        for (int g = 0; g < n_g32; ++g) {
            const uint8_t sc_u8 = w_sc_row[g];
            if (sc_u8 == optc::kMxfp4Ue8m0Nan) continue;
            const float sc = optc::ue8m0_to_f32(sc_u8);
            const uint8_t* qb = w_q4_row + (static_cast<size_t>(g) << 4);
            const float*   xb = x_f32    + (static_cast<size_t>(g) << 5);
            float blk = 0.0f;
            for (int p = 0; p < 16; ++p) {
                const uint8_t byte = qb[p];
                const float w0 = optc::kMxfp4E2M1Lut[byte & 0x0Fu];
                const float w1 = optc::kMxfp4E2M1Lut[(byte >> 4) & 0x0Fu];
                blk = std::fmaf(w0, xb[p * 2],     blk);
                blk = std::fmaf(w1, xb[p * 2 + 1], blk);
            }
            acc = std::fmaf(blk, sc, acc);
        }
        return acc;
    }

#if OPTC_TMOE_X86_64
#if !defined(_MSC_VER)
    __attribute__((target("avx2,fma")))
#endif
    static inline float dot_row_avx2(
        const uint8_t* w_q4_row,
        const uint8_t* w_sc_row,
        const float*   x_f32,
        int K
    ) noexcept {
        const __m128i lut_i8 = _mm_setr_epi8(
            0, 1, 2, 3, 4, 6, 8, 12,
            0, -1, -2, -3, -4, -6, -8, -12
        );
        const __m128i mask_lo = _mm_set1_epi8(0x0F);

        const int n_g32 = K >> 5;
        __m256 v_acc0 = _mm256_setzero_ps();
        __m256 v_acc1 = _mm256_setzero_ps();

        for (int g = 0; g < n_g32; ++g) {
            const uint8_t sc_u8 = w_sc_row[g];
            if (sc_u8 == optc::kMxfp4Ue8m0Nan) continue;
            const float sc_half = 0.5f * optc::ue8m0_to_f32(sc_u8);
            const __m256 v_sc = _mm256_set1_ps(sc_half);

            const __m128i packed = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(w_q4_row + (static_cast<size_t>(g) << 4)));
            const __m128i lo_nib = _mm_and_si128(packed, mask_lo);
            const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);

            const __m128i nib_0_15  = _mm_unpacklo_epi8(lo_nib, hi_nib);
            const __m128i nib_16_31 = _mm_unpackhi_epi8(lo_nib, hi_nib);

            const __m128i w_0_15_i8  = _mm_shuffle_epi8(lut_i8, nib_0_15);
            const __m128i w_16_31_i8 = _mm_shuffle_epi8(lut_i8, nib_16_31);

            const float* xb = x_f32 + (static_cast<size_t>(g) << 5);

            const __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_0_15_i8));
            const __m256 xf0 = _mm256_loadu_ps(xb + 0);
            __m256 blk0 = _mm256_mul_ps(wf0, xf0);

            const __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_0_15_i8, 8)));
            const __m256 xf1 = _mm256_loadu_ps(xb + 8);
            __m256 blk1 = _mm256_mul_ps(wf1, xf1);

            const __m256 wf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_16_31_i8));
            const __m256 xf2 = _mm256_loadu_ps(xb + 16);
            blk0 = _mm256_fmadd_ps(wf2, xf2, blk0);

            const __m256 wf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_16_31_i8, 8)));
            const __m256 xf3 = _mm256_loadu_ps(xb + 24);
            blk1 = _mm256_fmadd_ps(wf3, xf3, blk1);

            v_acc0 = _mm256_fmadd_ps(blk0, v_sc, v_acc0);
            v_acc1 = _mm256_fmadd_ps(blk1, v_sc, v_acc1);
        }

        const __m256 v_sum = _mm256_add_ps(v_acc0, v_acc1);
        const __m128 lo128 = _mm256_castps256_ps128(v_sum);
        const __m128 hi128 = _mm256_extractf128_ps(v_sum, 1);
        __m128 s = _mm_add_ps(lo128, hi128);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
#endif

    // Batch-execute `num_cold` experts in ONE parallel fan-out per phase (minimizes thread barrier overhead!)
    void run_experts_batch(
        const TieredMoeShape&   shape,
        const ExpertSlotLayout& layout,
        const uint8_t* const*   slab_ptrs, // [num_cold]
        int                     num_cold,
        const float*            X_f32,     // [T, H]
        int                     T,
        float*                  mid_buf,   // [num_cold * T * I]
        float*                  Y_out_f32, // [num_cold * T * H]
        bool                    force_scalar = false
    ) {
        if (num_cold <= 0 || T <= 0) return;
        const int H = shape.hidden_dim;
        const int I = shape.inter_dim;
        const size_t q4_h_stride = static_cast<size_t>(H >> 1);
        const size_t sc_h_stride = static_cast<size_t>(H >> 5);
        const size_t q4_i_stride = static_cast<size_t>(I >> 1);
        const size_t sc_i_stride = static_cast<size_t>(I >> 5);
        const bool avx2 = (!force_scalar) && use_avx2_;

        auto dot_fn = [&](const uint8_t* wq, const uint8_t* ws, const float* x, int K) noexcept -> float {
#if OPTC_TMOE_X86_64
            if (avx2) return dot_row_avx2(wq, ws, x, K);
#endif
            return dot_row_scalar(wq, ws, x, K);
        };

        const int total_i = num_cold * T * I;
        pool_.parallel_for_dynamic(total_i, 16, [&](int beg, int end) {
            for (int idx = beg; idx < end; ++idx) {
                const int ti = idx % (T * I);
                const int c  = idx / (T * I);
                const int t  = ti / I;
                const int r  = ti - t * I;
                const uint8_t* slab = slab_ptrs[c];
                const float* x_row = X_f32 + static_cast<size_t>(t) * static_cast<size_t>(H);

                const float up = dot_fn(
                    slab + layout.up_q4_off + static_cast<size_t>(r) * q4_h_stride,
                    slab + layout.up_sc_off + static_cast<size_t>(r) * sc_h_stride,
                    x_row, H);
                float val = 0.0f;
                if (shape.act == MoeActivationKind::SWIGLU) {
                    const float gate = dot_fn(
                        slab + layout.gate_q4_off + static_cast<size_t>(r) * q4_h_stride,
                        slab + layout.gate_sc_off + static_cast<size_t>(r) * sc_h_stride,
                        x_row, H);
                    const float sig = 1.0f / (1.0f + std::exp(-gate));
                    val = (gate * sig) * up;
                } else {
                    const float rr = (up > 0.0f) ? up : 0.0f;
                    const float sq = rr * rr;
                    val = (shape.clamp_scale > 0.0f) ? (shape.clamp_scale * std::tanh(sq / shape.clamp_scale)) : sq;
                }
                mid_buf[idx] = val;
            }
        });

        const int total_h = num_cold * T * H;
        pool_.parallel_for_dynamic(total_h, 32, [&](int beg, int end) {
            for (int idx = beg; idx < end; ++idx) {
                const int th = idx % (T * H);
                const int c  = idx / (T * H);
                const int t  = th / H;
                const int r  = th - t * H;
                const uint8_t* slab = slab_ptrs[c];
                const float* m_row = mid_buf +
                    (static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t)) * static_cast<size_t>(I);
                Y_out_f32[idx] = dot_fn(
                    slab + layout.down_q4_off + static_cast<size_t>(r) * q4_i_stride,
                    slab + layout.down_sc_off + static_cast<size_t>(r) * sc_i_stride,
                    m_row, I);
            }
        });
    }

private:
    CpuWorkerPool pool_;
    bool          use_avx2_ = false;
};

// ============================================================================
// 5. Tier 2 — Direct Unbuffered IOCP / DMA Async NVMe Expert Pack (`OPMEv001`)
// ============================================================================
static constexpr char     kOpMePackMagic[8] = {'O', 'P', 'M', 'E', 'v', '0', '0', '1'};
static constexpr uint32_t kOpMePackVersion   = 1u;
static constexpr uint32_t kOpMePackVersionV2 = 2u;

struct alignas(8) OpMePackHeader {
    char     magic[8];
    uint32_t version;
    uint32_t act_kind;
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t hidden_dim;
    uint32_t inter_dim;
    uint64_t slab_bytes;
    uint64_t data_offset; // >= 4096, 4096-byte aligned start of contiguous [L * E, slab_bytes] slabs
    uint64_t total_slabs;
    uint64_t header_crc_fnv1a;
    // v2 extension fields (zeros in v1 MXFP4 packs for 100% backward compatibility)
    uint32_t quant_kind;       // 0 = MXFP4_G32, 1 = EXL3_MUL1, 2 = EXL3_MCG
    uint32_t exl3_bits_x2;     // 0 for MXFP4_G32; {2,3,4,5,6,7,8,10,12,14,16} for EXL3_MUL1/EXL3_MCG
    uint64_t ext_crc_fnv1a;    // FNV-1a-64 over [quant_kind, exl3_bits_x2] when version == 2
    uint8_t  reserved[432];
};
static_assert(sizeof(OpMePackHeader) == 512, "OpMePackHeader must be exactly 512 bytes");
static_assert(offsetof(OpMePackHeader, header_crc_fnv1a) == 56, "OpMePackHeader CRC offset mismatch");
static_assert(offsetof(OpMePackHeader, quant_kind) == 64, "OpMePackHeader ext offset mismatch");

struct Tier2NvmeReadReq {
    int   layer     = 0;
    int   expert_id = 0;
    void* dst_4k    = nullptr; // 4 KiB-aligned destination buffer (>= slab_bytes)
};

struct Tier2NvmeStats {
    uint64_t reads_completed = 0;
    uint64_t bytes_read      = 0;
    double   total_read_ms   = 0.0;
    bool     direct_iocp     = false;
};

class Tier2NvmeExpertStore {
public:
    Tier2NvmeExpertStore() = default;
    ~Tier2NvmeExpertStore() { close(); }

    Tier2NvmeExpertStore(const Tier2NvmeExpertStore&) = delete;
    Tier2NvmeExpertStore& operator=(const Tier2NvmeExpertStore&) = delete;

    // Create a 4 KiB-aligned verified `OPMEv001` expert pack file on NVMe/disk.
    static bool write_pack_file(
        const std::filesystem::path& path,
        const TieredMoeShape& shape,
        const ExpertSlotLayout& layout,
        const std::function<void(int layer, int expert_id, uint8_t* dst_slab)>& fill_slab_fn
    ) {
        if (!shape.valid() || layout.slab_bytes == 0 || (layout.slab_bytes & 4095ULL) != 0ULL) {
            return false;
        }
        uint64_t total_slabs = 0;
        if (!checked_mul_u64(static_cast<uint64_t>(shape.num_layers), static_cast<uint64_t>(shape.num_experts), total_slabs)) {
            return false;
        }
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;

        OpMePackHeader hdr{};
        std::memcpy(hdr.magic, kOpMePackMagic, 8);
        const bool is_v2     = (shape.quant_kind != SlabQuantKind::MXFP4_G32);
        hdr.version          = is_v2 ? kOpMePackVersionV2 : kOpMePackVersion;
        hdr.act_kind         = static_cast<uint32_t>(shape.act);
        hdr.num_layers       = static_cast<uint32_t>(shape.num_layers);
        hdr.num_experts      = static_cast<uint32_t>(shape.num_experts);
        hdr.hidden_dim       = static_cast<uint32_t>(shape.hidden_dim);
        hdr.inter_dim        = static_cast<uint32_t>(shape.inter_dim);
        hdr.slab_bytes       = layout.slab_bytes;
        hdr.data_offset      = 4096ULL;
        hdr.total_slabs      = total_slabs;
        hdr.header_crc_fnv1a = optc::fnv1a_64(&hdr, offsetof(OpMePackHeader, header_crc_fnv1a));
        if (is_v2) {
            hdr.quant_kind    = static_cast<uint32_t>(shape.quant_kind);
            hdr.exl3_bits_x2  = static_cast<uint32_t>(shape.exl3_bits_x2);
            hdr.ext_crc_fnv1a = optc::fnv1a_64(&hdr.quant_kind, sizeof(uint32_t) * 2ULL);
        }

        std::vector<uint8_t> hdr_page(4096ULL, 0u);
        std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(hdr_page.data()), static_cast<std::streamsize>(hdr_page.size()));
        if (!ofs.good()) return false;

        std::vector<uint8_t> slab(static_cast<size_t>(layout.slab_bytes), 0u);
        for (int l = 0; l < shape.num_layers; ++l) {
            for (int e = 0; e < shape.num_experts; ++e) {
                std::memset(slab.data(), 0, slab.size());
                if (fill_slab_fn) fill_slab_fn(l, e, slab.data());
                ofs.write(reinterpret_cast<const char*>(slab.data()), static_cast<std::streamsize>(slab.size()));
                if (!ofs.good()) return false;
            }
        }
        ofs.flush();
        return ofs.good();
    }

    bool open(const std::filesystem::path& path, bool force_buffered = false) {
        close();
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) return false;
        OpMePackHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs.good()) return false;
        if (std::memcmp(hdr.magic, kOpMePackMagic, 8) != 0 ||
            (hdr.version != kOpMePackVersion && hdr.version != kOpMePackVersionV2)) {
            return false;
        }
        const uint64_t calc_crc = optc::fnv1a_64(&hdr, offsetof(OpMePackHeader, header_crc_fnv1a));
        if (calc_crc != hdr.header_crc_fnv1a) return false;
        if (hdr.version == kOpMePackVersion) {
            hdr.quant_kind   = static_cast<uint32_t>(SlabQuantKind::MXFP4_G32);
            hdr.exl3_bits_x2 = 0u;
        } else {
            const uint64_t calc_ext = optc::fnv1a_64(&hdr.quant_kind, sizeof(uint32_t) * 2ULL);
            if (calc_ext != hdr.ext_crc_fnv1a) return false;
            if (hdr.quant_kind > static_cast<uint32_t>(SlabQuantKind::EXL3_MCG)) return false;
        }

        // Strict geometry, alignment & checked-overflow validation
        if (hdr.act_kind > 1u || hdr.num_layers == 0u || hdr.num_experts == 0u ||
            hdr.hidden_dim == 0u || (hdr.hidden_dim % 32u) != 0u ||
            hdr.inter_dim == 0u || (hdr.inter_dim % 32u) != 0u ||
            hdr.num_layers > static_cast<uint32_t>((std::numeric_limits<int>::max)()) ||
            hdr.num_experts > static_cast<uint32_t>((std::numeric_limits<int>::max)()) ||
            hdr.hidden_dim > static_cast<uint32_t>((std::numeric_limits<int>::max)()) ||
            hdr.inter_dim > static_cast<uint32_t>((std::numeric_limits<int>::max)())) {
            return false;
        }
        if (hdr.data_offset < 4096ULL || (hdr.data_offset & 4095ULL) != 0ULL ||
            hdr.slab_bytes == 0ULL || (hdr.slab_bytes & 4095ULL) != 0ULL) {
            return false;
        }
        uint64_t expected_slabs = 0;
        if (!checked_mul_u64(static_cast<uint64_t>(hdr.num_layers), static_cast<uint64_t>(hdr.num_experts), expected_slabs) ||
            hdr.total_slabs != expected_slabs) {
            return false;
        }
        TieredMoeShape hdr_shape{};
        hdr_shape.num_layers   = static_cast<int>(hdr.num_layers);
        hdr_shape.num_experts  = static_cast<int>(hdr.num_experts);
        hdr_shape.top_k        = 1;
        hdr_shape.hidden_dim   = static_cast<int>(hdr.hidden_dim);
        hdr_shape.inter_dim    = static_cast<int>(hdr.inter_dim);
        hdr_shape.act          = static_cast<MoeActivationKind>(hdr.act_kind);
        hdr_shape.quant_kind   = static_cast<SlabQuantKind>(hdr.quant_kind);
        hdr_shape.exl3_bits_x2 = static_cast<int>(hdr.exl3_bits_x2);
        if (!hdr_shape.valid()) return false;
        const ExpertSlotLayout expected_layout = ExpertSlotLayout::compute(hdr_shape);
        if (hdr.slab_bytes != expected_layout.slab_bytes) return false;

        uint64_t payload_bytes = 0, min_file_size = 0;
        if (!checked_mul_u64(hdr.total_slabs, hdr.slab_bytes, payload_bytes) ||
            !checked_add_u64(hdr.data_offset, payload_bytes, min_file_size)) {
            return false;
        }

        std::error_code ec;
        const uint64_t fsz = std::filesystem::file_size(path, ec);
        if (ec || fsz < min_file_size) return false;
        ifs.close();

        hdr_  = hdr;
        path_ = path;

#ifdef _WIN32
        const std::wstring wpath = path.wstring();
        if (!force_buffered) {
            file_handle_ = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                FILE_SHARE_READ,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr);
            if (file_handle_ != INVALID_HANDLE_VALUE) {
                iocp_handle_ = CreateIoCompletionPort(file_handle_, nullptr, 0, 0);
                if (iocp_handle_ != nullptr) {
                    direct_iocp_ = true;
                } else {
                    CloseHandle(file_handle_);
                    file_handle_ = INVALID_HANDLE_VALUE;
                }
            }
        }
        if (file_handle_ == INVALID_HANDLE_VALUE) {
            file_handle_ = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                FILE_SHARE_READ,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr);
            if (file_handle_ == INVALID_HANDLE_VALUE) return false;
            iocp_handle_ = CreateIoCompletionPort(file_handle_, nullptr, 0, 0);
            if (iocp_handle_ == nullptr) {
                CloseHandle(file_handle_);
                file_handle_ = INVALID_HANDLE_VALUE;
                return false;
            }
            direct_iocp_ = false;
        }
#else
        (void)force_buffered;
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        direct_iocp_ = false;
#endif
        open_ = true;
        return true;
    }

    void close() noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        open_ = false;
        direct_iocp_ = false;
#ifdef _WIN32
        if (iocp_handle_ != nullptr) {
            CloseHandle(iocp_handle_);
            iocp_handle_ = nullptr;
        }
        if (file_handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_handle_);
            file_handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    bool is_open() const noexcept { return open_; }
    bool using_direct_iocp() const noexcept { return direct_iocp_; }
    const OpMePackHeader& header() const noexcept { return hdr_; }

    bool matches_shape(const TieredMoeShape& shape, const ExpertSlotLayout& layout) const noexcept {
        if (!open_) return false;
        return hdr_.act_kind == static_cast<uint32_t>(shape.act) &&
               hdr_.quant_kind == static_cast<uint32_t>(shape.quant_kind) &&
               hdr_.exl3_bits_x2 == static_cast<uint32_t>(shape.exl3_bits_x2) &&
               hdr_.num_layers == static_cast<uint32_t>(shape.num_layers) &&
               hdr_.num_experts == static_cast<uint32_t>(shape.num_experts) &&
               hdr_.hidden_dim == static_cast<uint32_t>(shape.hidden_dim) &&
               hdr_.inter_dim == static_cast<uint32_t>(shape.inter_dim) &&
               hdr_.slab_bytes == layout.slab_bytes;
    }

    uint64_t slab_file_offset(int layer, int expert_id) const noexcept {
        const uint64_t idx = static_cast<uint64_t>(layer) * static_cast<uint64_t>(hdr_.num_experts) +
                             static_cast<uint64_t>(expert_id);
        return hdr_.data_offset + idx * hdr_.slab_bytes;
    }

    // Thread-safe pipelined IOCP batch read of `reqs` into 4 KiB-aligned destination buffers.
    // On any I/O failure on Windows, cancels and drains ALL in-flight overlapped reads before
    // returning so the kernel never writes into unwound stack `OVERLAPPED` structures.
    bool read_experts_batch(
        const Tier2NvmeReadReq* reqs,
        size_t count,
        int queue_depth = 4,
        Tier2NvmeStats* out_stats = nullptr
    ) const {
        if (out_stats) *out_stats = Tier2NvmeStats{};
        std::lock_guard<std::mutex> lk(io_mu_);
        if (!open_ || (count > 0 && reqs == nullptr)) return false;
        if (count == 0) return true;

        const auto t0 = std::chrono::steady_clock::now();
        const int qd = (std::max)(1, (std::min)(queue_depth, 16));
        const uint64_t slab_sz = hdr_.slab_bytes;

        for (size_t i = 0; i < count; ++i) {
            if (reqs[i].layer < 0 || static_cast<uint32_t>(reqs[i].layer) >= hdr_.num_layers ||
                reqs[i].expert_id < 0 || static_cast<uint32_t>(reqs[i].expert_id) >= hdr_.num_experts ||
                reqs[i].dst_4k == nullptr) {
                return false;
            }
            if (direct_iocp_ && (reinterpret_cast<uintptr_t>(reqs[i].dst_4k) & 4095ULL) != 0ULL) {
                return false;
            }
        }

#ifdef _WIN32
        struct IoSlot {
            OVERLAPPED ov{};
            size_t     req_idx = 0;
            uint64_t   bytes_done = 0;
            bool       in_flight = false;
        };
        std::vector<IoSlot> slots(static_cast<size_t>(qd));
        size_t next_submit = 0;
        size_t in_flight = 0;
        bool ok = true;
        bool cancelled = false;

        auto cancel_all = [&]() {
            if (!cancelled && in_flight > 0) {
                (void)CancelIoEx(file_handle_, nullptr);
                cancelled = true;
            }
        };

        auto submit_chunk = [&](IoSlot& sl) -> bool {
            const Tier2NvmeReadReq& r = reqs[sl.req_idx];
            const uint64_t file_off = slab_file_offset(r.layer, r.expert_id) + sl.bytes_done;
            const uint64_t rem = slab_sz - sl.bytes_done;
            const DWORD to_read = static_cast<DWORD>((std::min)(rem, static_cast<uint64_t>(4ULL << 20)));
            std::memset(&sl.ov, 0, sizeof(OVERLAPPED));
            sl.ov.Offset     = static_cast<DWORD>(file_off & 0xFFFFFFFFULL);
            sl.ov.OffsetHigh = static_cast<DWORD>(file_off >> 32);
            uint8_t* dst = static_cast<uint8_t*>(r.dst_4k) + sl.bytes_done;
            const BOOL res = ReadFile(file_handle_, dst, to_read, nullptr, &sl.ov);
            if (!res) {
                const DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) return false;
            }
            sl.in_flight = true;
            ++in_flight;
            return true;
        };

        for (int s = 0; s < qd && next_submit < count; ++s) {
            slots[static_cast<size_t>(s)].req_idx    = next_submit++;
            slots[static_cast<size_t>(s)].bytes_done = 0;
            if (!submit_chunk(slots[static_cast<size_t>(s)])) {
                ok = false;
                cancel_all();
                break;
            }
        }

        while (in_flight > 0) {
            DWORD bytes_xfer = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED pov = nullptr;
            const BOOL gq = GetQueuedCompletionStatus(iocp_handle_, &bytes_xfer, &key, &pov, INFINITE);
            if (!pov) {
                ok = false;
                const DWORD err = GetLastError();
                if (err == ERROR_ABANDONED_WAIT_0 || err == ERROR_INVALID_HANDLE) {
                    break;
                }
                cancel_all();
                continue;
            }
            auto* sl = reinterpret_cast<IoSlot*>(pov);
            sl->in_flight = false;
            --in_flight;

            if (!gq || bytes_xfer == 0) {
                ok = false;
                cancel_all();
                continue;
            }
            sl->bytes_done += static_cast<uint64_t>(bytes_xfer);
            if (ok && sl->bytes_done < slab_sz) {
                if (!submit_chunk(*sl)) {
                    ok = false;
                    cancel_all();
                }
            } else if (ok && next_submit < count) {
                sl->req_idx    = next_submit++;
                sl->bytes_done = 0;
                if (!submit_chunk(*sl)) {
                    ok = false;
                    cancel_all();
                }
            }
        }
#else
        bool ok = true;
        constexpr uint64_t kMaxOffT = static_cast<uint64_t>((std::numeric_limits<off_t>::max)());
        for (size_t i = 0; i < count; ++i) {
            const uint64_t base_off = slab_file_offset(reqs[i].layer, reqs[i].expert_id);
            uint64_t done = 0;
            while (done < slab_sz) {
                uint64_t cur_off = 0;
                if (!checked_add_u64(base_off, done, cur_off) || cur_off > kMaxOffT) {
                    ok = false;
                    break;
                }
                const ssize_t n = ::pread(
                    fd_,
                    static_cast<uint8_t*>(reqs[i].dst_4k) + done,
                    static_cast<size_t>(slab_sz - done),
                    static_cast<off_t>(cur_off));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    break;
                }
                if (n == 0) { ok = false; break; }
                done += static_cast<uint64_t>(n);
            }
            if (!ok) break;
        }
#endif
        const auto t1 = std::chrono::steady_clock::now();
        if (out_stats) {
            out_stats->reads_completed = ok ? static_cast<uint64_t>(count) : 0ULL;
            out_stats->bytes_read      = ok ? (static_cast<uint64_t>(count) * slab_sz) : 0ULL;
            out_stats->total_read_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
            out_stats->direct_iocp     = direct_iocp_;
        }
        return ok;
    }

    bool read_expert_sync(int layer, int expert_id, void* dst_4k, Tier2NvmeStats* out_stats = nullptr) const {
        Tier2NvmeReadReq req{layer, expert_id, dst_4k};
        return read_experts_batch(&req, 1, 1, out_stats);
    }

private:
    mutable std::mutex    io_mu_;
    bool                  open_        = false;
    bool                  direct_iocp_ = false;
    OpMePackHeader        hdr_{};
    std::filesystem::path path_;
#ifdef _WIN32
    HANDLE                file_handle_ = INVALID_HANDLE_VALUE;
    HANDLE                iocp_handle_ = nullptr;
#else
    int                   fd_          = -1;
#endif
};

// ============================================================================
// 6. Tier 1 — Chunked Pinned Host RAM Cold Expert Store (4 KiB-Aligned, Refcount-Pinned)
// ============================================================================
class Tier1HostExpertStore {
public:
    Tier1HostExpertStore() = default;
    ~Tier1HostExpertStore() { release(); }

    Tier1HostExpertStore(const Tier1HostExpertStore&) = delete;
    Tier1HostExpertStore& operator=(const Tier1HostExpertStore&) = delete;

    // Allocate `capacity_slots` 4 KiB-aligned host slabs.
    // When `OPTC_M5_CHUNKED_PIN=1` (default ON) or `chunk_bytes_override > 0`:
    //   - Allocates fixed-size chunks (default 256 MiB, integer number of slabs so NO slab ever
    //     crosses a chunk boundary) and greedily pins chunks via `cudaHostAlloc` up to a safe OS
    //     headroom cap (`OPTC_M5_PINNED_BUDGET_MB`, auto-sized to keep >= ~10-11 GiB OS headroom),
    //     falling back to pageable 4 KiB-aligned chunks ONLY for any remaining overflow slabs.
    // When `OPTC_M5_CHUNKED_PIN=0` (and `chunk_bytes_override == 0`):
    //   - Exact legacy monolithic single-buffer allocation (all-or-nothing).
    bool allocate(
        const TieredMoeShape& shape,
        const ExpertSlotLayout& layout,
        int capacity_slots,
        bool use_cuda_pinned,
        size_t chunk_bytes_override = 0,
        int64_t pinned_budget_bytes_override = -1
    ) {
        release();
        if (!shape.valid() || layout.slab_bytes == 0 || (layout.slab_bytes & 4095ULL) != 0ULL || capacity_slots <= 0) {
            return false;
        }
        size_t total_bytes = 0;
        if (!checked_mul_size(static_cast<size_t>(capacity_slots), static_cast<size_t>(layout.slab_bytes), total_bytes)) {
            return false;
        }
        size_t total_exp = 0;
        if (!checked_mul_size(static_cast<size_t>(shape.num_layers), static_cast<size_t>(shape.num_experts), total_exp)) {
            return false;
        }

        const bool use_chunked = (chunk_bytes_override > 0) || m5_chunked_pin_enabled();
        const size_t slab_b = static_cast<size_t>(layout.slab_bytes);

        if (!use_chunked) {
            // Exact legacy monolithic single-buffer fallback (`OPTC_M5_CHUNKED_PIN=0`)
            Chunk c{};
            c.num_slots = capacity_slots;
            c.bytes     = total_bytes;
            if (use_cuda_pinned) {
                if (total_bytes > (std::numeric_limits<size_t>::max)() - 4096ULL) {
                    return false;
                }
                void* p = nullptr;
                const cudaError_t ce = cudaHostAlloc(&p, total_bytes + 4096ULL, cudaHostAllocDefault);
                if (ce != cudaSuccess || p == nullptr) {
                    (void)cudaGetLastError();
                    release();
                    return false;
                }
                c.raw_ptr = static_cast<uint8_t*>(p);
                const uintptr_t aligned = (reinterpret_cast<uintptr_t>(c.raw_ptr) + 4095ULL) & ~static_cast<uintptr_t>(4095ULL);
                c.aligned_ptr = reinterpret_cast<uint8_t*>(aligned);
                c.pinned      = true;
            } else {
                void* p = aligned_alloc_4k(total_bytes);
                if (p == nullptr) {
                    release();
                    return false;
                }
                c.raw_ptr     = static_cast<uint8_t*>(p);
                c.aligned_ptr = c.raw_ptr;
                c.pinned      = false;
            }
            chunks_.push_back(c);
            slabs_per_chunk_   = capacity_slots;
            cuda_pinned_slots_ = c.pinned ? capacity_slots : 0;
            cuda_pinned_bytes_ = c.pinned ? total_bytes : 0;
            chunked_mode_      = false;
        } else {
            const size_t target_chunk_bytes = (chunk_bytes_override > 0) ? chunk_bytes_override : m5_chunk_bytes_config();
            const int spc_raw = (std::max)(1, static_cast<int>(target_chunk_bytes / slab_b));
            slabs_per_chunk_ = (std::min)(capacity_slots, spc_raw);
            chunked_mode_    = true;

            // Compute safe pinned host-RAM budget (keeping >= ~10-11 GiB OS headroom on >=32 GiB hosts)
            size_t pinned_budget_bytes = 0;
            if (use_cuda_pinned) {
                if (pinned_budget_bytes_override >= 0) {
                    pinned_budget_bytes = static_cast<size_t>(pinned_budget_bytes_override);
                } else {
                    const int64_t env_mb = m5_pinned_budget_mb_override();
                    if (env_mb >= 0) {
                        const uint64_t mb_u64 = static_cast<uint64_t>(env_mb);
                        pinned_budget_bytes = (mb_u64 >= (static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) >> 20))
                            ? (std::numeric_limits<size_t>::max)()
                            : static_cast<size_t>(mb_u64 << 20);
                    } else {
                        uint64_t total_phys = 0, avail_phys = 0;
                        if (query_host_memory_bytes(total_phys, avail_phys)) {
                            const uint64_t total_headroom = (total_phys >= (32ULL << 30))
                                ? (11ULL << 30)
                                : (std::max)(1ULL << 30, total_phys / 4ULL);
                            const uint64_t avail_headroom = (total_phys >= (32ULL << 30))
                                ? (10ULL << 30)
                                : (std::max)(1ULL << 30, total_phys / 4ULL);
                            const uint64_t by_total = (total_phys > total_headroom) ? (total_phys - total_headroom) : 0ULL;
                            const uint64_t by_avail = (avail_phys > avail_headroom) ? (avail_phys - avail_headroom) : 0ULL;
                            uint64_t auto_budget = (std::min)(by_total, by_avail);
                            // Allow small pools (<= 256 MiB, e.g. unit tests) to pin cleanly as long as >= 1 GiB is free
                            if (total_bytes <= (256ULL << 20) && avail_phys > static_cast<uint64_t>(total_bytes) + (1ULL << 30)) {
                                auto_budget = (std::max)(auto_budget, static_cast<uint64_t>(total_bytes));
                            }
                            pinned_budget_bytes = (auto_budget > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()))
                                ? (std::numeric_limits<size_t>::max)()
                                : static_cast<size_t>(auto_budget);
                        } else {
                            pinned_budget_bytes = total_bytes;
                        }
                    }
                }
            }

            const int num_chunks = (capacity_slots + slabs_per_chunk_ - 1) / slabs_per_chunk_;
            chunks_.reserve(static_cast<size_t>(num_chunks));
            bool pin_exhausted = !use_cuda_pinned;
            int remaining = capacity_slots;
            while (remaining > 0) {
                const int n_slots = (std::min)(slabs_per_chunk_, remaining);
                const size_t c_bytes = static_cast<size_t>(n_slots) * slab_b;
                Chunk c{};
                c.num_slots = n_slots;
                c.bytes     = c_bytes;

                bool try_pin = (!pin_exhausted) && (c_bytes <= pinned_budget_bytes) &&
                               (cuda_pinned_bytes_ <= pinned_budget_bytes - c_bytes);
                if (try_pin && c_bytes <= (std::numeric_limits<size_t>::max)() - 4096ULL) {
                    void* p = nullptr;
                    const cudaError_t ce = cudaHostAlloc(&p, c_bytes + 4096ULL, cudaHostAllocDefault);
                    if (ce == cudaSuccess && p != nullptr) {
                        c.raw_ptr = static_cast<uint8_t*>(p);
                        const uintptr_t aligned =
                            (reinterpret_cast<uintptr_t>(c.raw_ptr) + 4095ULL) & ~static_cast<uintptr_t>(4095ULL);
                        c.aligned_ptr = reinterpret_cast<uint8_t*>(aligned);
                        c.pinned      = true;
                        cuda_pinned_slots_ += n_slots;
                        cuda_pinned_bytes_ += c_bytes;
                    } else {
                        (void)cudaGetLastError();
                        pin_exhausted = true;
                    }
                }

                if (c.raw_ptr == nullptr) {
                    void* p = aligned_alloc_4k(c_bytes);
                    if (p == nullptr) {
                        release();
                        return false;
                    }
                    c.raw_ptr     = static_cast<uint8_t*>(p);
                    c.aligned_ptr = c.raw_ptr;
                    c.pinned      = false;
                }

                chunks_.push_back(c);
                remaining -= n_slots;
            }
        }

        shape_          = shape;
        layout_         = layout;
        capacity_slots_ = capacity_slots;
        total_bytes_    = total_bytes;
        expert_to_slot_.assign(total_exp, -1);
        slot_to_layer_.assign(static_cast<size_t>(capacity_slots_), -1);
        slot_to_expert_.assign(static_cast<size_t>(capacity_slots_), -1);
        slot_pin_count_.assign(static_cast<size_t>(capacity_slots_), 0u);
        layer_pinned_count_.assign(static_cast<size_t>(shape_.num_layers), 0);
        next_evict_hand_    = 0;
        next_pinned_hand_   = 0;
        next_pageable_hand_ = cuda_pinned_slots_;
        return true;
    }

    void release() noexcept {
        drain_all_deferred_unpins();
        for (auto& d : deferred_unpins_) {
            if (d.ev != nullptr) {
                (void)cudaEventDestroy(d.ev);
                d.ev = nullptr;
            }
            d.slots.clear();
            d.active = false;
        }
        deferred_unpins_.clear();
        for (auto& c : chunks_) {
            if (c.raw_ptr != nullptr) {
                if (c.pinned) {
                    (void)cudaFreeHost(c.raw_ptr);
                } else {
                    aligned_free_4k(c.raw_ptr);
                }
                c.raw_ptr     = nullptr;
                c.aligned_ptr = nullptr;
            }
        }
        chunks_.clear();
        slabs_per_chunk_    = 0;
        cuda_pinned_slots_  = 0;
        cuda_pinned_bytes_  = 0;
        chunked_mode_       = false;
        total_bytes_        = 0;
        capacity_slots_     = 0;
        next_evict_hand_    = 0;
        next_pinned_hand_   = 0;
        next_pageable_hand_ = 0;
        shape_              = TieredMoeShape{};
        layout_             = ExpertSlotLayout{};
        expert_to_slot_.clear();
        slot_to_layer_.clear();
        slot_to_expert_.clear();
        slot_pin_count_.clear();
        layer_pinned_count_.clear();
    }

    bool is_allocated() const noexcept { return !chunks_.empty() && capacity_slots_ > 0; }
    bool is_cuda_pinned() const noexcept { return cuda_pinned_slots_ > 0; }
    bool is_fully_pinned() const noexcept { return capacity_slots_ > 0 && cuda_pinned_slots_ == capacity_slots_; }
    bool is_chunked_mode() const noexcept { return chunked_mode_; }
    int  capacity_slots() const noexcept { return capacity_slots_; }
    int  cuda_pinned_slots() const noexcept { return cuda_pinned_slots_; }
    size_t cuda_pinned_bytes() const noexcept { return cuda_pinned_bytes_; }
    int  num_chunks() const noexcept { return static_cast<int>(chunks_.size()); }
    int  slabs_per_chunk() const noexcept { return slabs_per_chunk_; }
    size_t allocated_bytes() const noexcept { return total_bytes_; }

    bool is_slot_cuda_pinned(int slot) const noexcept {
        if (slot < 0 || slot >= capacity_slots_ || chunks_.empty() || slabs_per_chunk_ <= 0) return false;
        return chunks_[static_cast<size_t>(slot / slabs_per_chunk_)].pinned;
    }

    // Alias matching M5 Tier-1 pinned-vs-pageable check (`is_slot_pinned(slot) == is_slot_cuda_pinned(slot)`).
    bool is_slot_pinned(int slot) const noexcept { return is_slot_cuda_pinned(slot); }

    int layer_pin_quota(int layer) const noexcept {
        if (!is_allocated() || shape_.num_layers <= 0 || layer < 0 || layer >= shape_.num_layers) return 0;
        const int base = cuda_pinned_slots_ / shape_.num_layers;
        const int rem  = cuda_pinned_slots_ % shape_.num_layers;
        return base + ((layer < rem) ? 1 : 0);
    }

    int layer_cuda_pinned_slots(int layer) const noexcept {
        if (!is_allocated() || layer < 0 || layer >= static_cast<int>(layer_pinned_count_.size())) return 0;
        return layer_pinned_count_[static_cast<size_t>(layer)];
    }

    int find_slot(int layer, int expert_id) const noexcept {
        if (!is_allocated() || layer < 0 || layer >= shape_.num_layers ||
            expert_id < 0 || expert_id >= shape_.num_experts) {
            return -1;
        }
        return expert_to_slot_[static_cast<size_t>(layer) * static_cast<size_t>(shape_.num_experts) +
                               static_cast<size_t>(expert_id)];
    }

    uint8_t* slot_ptr(int slot) noexcept {
        if (slot < 0 || slot >= capacity_slots_ || chunks_.empty() || slabs_per_chunk_ <= 0) return nullptr;
        const size_t ci = static_cast<size_t>(slot / slabs_per_chunk_);
        const size_t si = static_cast<size_t>(slot % slabs_per_chunk_);
        return chunks_[ci].aligned_ptr + si * static_cast<size_t>(layout_.slab_bytes);
    }

    const uint8_t* slot_ptr(int slot) const noexcept {
        if (slot < 0 || slot >= capacity_slots_ || chunks_.empty() || slabs_per_chunk_ <= 0) return nullptr;
        const size_t ci = static_cast<size_t>(slot / slabs_per_chunk_);
        const size_t si = static_cast<size_t>(slot % slabs_per_chunk_);
        return chunks_[ci].aligned_ptr + si * static_cast<size_t>(layout_.slab_bytes);
    }

    // Alias for clarity (`slab_ptr` == `slot_ptr`, O(1) via chunk table)
    uint8_t* slab_ptr(int slot) noexcept { return slot_ptr(slot); }
    const uint8_t* slab_ptr(int slot) const noexcept { return slot_ptr(slot); }

    const uint8_t* expert_ptr(int layer, int expert_id) const noexcept {
        const int s = find_slot(layer, expert_id);
        return (s >= 0) ? slot_ptr(s) : nullptr;
    }

    // Slot pinning / refcounting prevents eviction of active DMA / CPU-GEMV / async-swap source slabs.
    bool pin_slot(int slot) noexcept {
        if (!is_allocated() || slot < 0 || slot >= capacity_slots_) return false;
        ++slot_pin_count_[static_cast<size_t>(slot)];
        return true;
    }

    void unpin_slot(int slot) noexcept {
        if (!is_allocated() || slot < 0 || slot >= capacity_slots_) return;
        uint32_t& c = slot_pin_count_[static_cast<size_t>(slot)];
        if (c > 0u) --c;
    }

    uint32_t pin_count(int slot) const noexcept {
        poll_deferred_unpins();
        if (!is_allocated() || slot < 0 || slot >= capacity_slots_) return 0u;
        return slot_pin_count_[static_cast<size_t>(slot)];
    }

    int pinned_slot_total() const noexcept {
        poll_deferred_unpins();
        int n = 0;
        for (uint32_t c : slot_pin_count_) {
            if (c > 0u) ++n;
        }
        return n;
    }

    // Lever #3: Deferred unpin ring owned by Tier-1 (destruction-order independent of any dispatcher!).
    // Records an internal `cudaEventDisableTiming` event on `st` right after slab H2D so callers never
    // need per-layer `cudaEventSynchronize` just to release Tier-1 refcounts!
    bool defer_unpin_on_stream(cudaStream_t st, const int* slots, size_t count) noexcept {
        if (!is_allocated() || slots == nullptr || count == 0) return true;
        poll_deferred_unpins();
        constexpr size_t kMaxDeferredEntries = 8u;
        DeferredEventUnpin* target = nullptr;
        for (auto& d : deferred_unpins_) {
            if (!d.active) {
                target = &d;
                break;
            }
        }
        if (target == nullptr) {
            if (deferred_unpins_.size() < kMaxDeferredEntries) {
                DeferredEventUnpin entry{};
                if (cudaEventCreateWithFlags(&entry.ev, cudaEventDisableTiming) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return false;
                }
                deferred_unpins_.push_back(std::move(entry));
                target = &deferred_unpins_.back();
            } else {
                // Reclaim oldest active entry
                target = &deferred_unpins_[0];
                if (target->ev != nullptr) {
                    (void)cudaEventSynchronize(target->ev);
                }
                for (int s : target->slots) unpin_slot_internal(s);
                target->slots.clear();
                target->active = false;
            }
        }
        if (cudaEventRecord(target->ev, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        target->slots.assign(slots, slots + count);
        target->active = true;
        return true;
    }

    void poll_deferred_unpins() const noexcept {
        if (deferred_unpins_.empty()) return;
        for (auto& d : deferred_unpins_) {
            if (!d.active) continue;
            const cudaError_t q = cudaEventQuery(d.ev);
            if (q == cudaErrorNotReady) continue;
            if (q != cudaSuccess) (void)cudaGetLastError();
            for (int s : d.slots) unpin_slot_internal(s);
            d.slots.clear();
            d.active = false;
        }
    }

    void drain_deferred_unpins_for_slot(int slot) const noexcept {
        if (deferred_unpins_.empty() || slot < 0 || slot >= capacity_slots_) return;
        poll_deferred_unpins();
        if (slot_pin_count_[static_cast<size_t>(slot)] == 0u) return;
        for (auto& d : deferred_unpins_) {
            if (!d.active) continue;
            bool found = false;
            for (int s : d.slots) {
                if (s == slot) { found = true; break; }
            }
            if (!found) continue;
            if (cudaEventQuery(d.ev) == cudaErrorNotReady) {
                (void)cudaEventSynchronize(d.ev);
            }
            for (int s : d.slots) unpin_slot_internal(s);
            d.slots.clear();
            d.active = false;
        }
    }

    void drain_all_deferred_unpins() const noexcept {
        if (deferred_unpins_.empty()) return;
        for (auto& d : deferred_unpins_) {
            if (!d.active) continue;
            if (d.ev != nullptr && cudaEventQuery(d.ev) == cudaErrorNotReady) {
                (void)cudaEventSynchronize(d.ev);
            }
            for (int s : d.slots) unpin_slot_internal(s);
            d.slots.clear();
            d.active = false;
        }
    }

    // Reserve an unpinned victim slot (leaving `expert_to_slot_` unmapped until `commit_reserved_slot`!)
    // Returns slot index >= 0 (with `pin_count == 1`), or `-1` cleanly if ALL slots are currently pinned.
    int reserve_unmapped_slot() noexcept {
        poll_deferred_unpins();
        if (!is_allocated() || capacity_slots_ <= 0) return -1;
        for (int probe = 0; probe < capacity_slots_; ++probe) {
            const int slot = (next_evict_hand_ + probe) % capacity_slots_;
            if (slot_pin_count_[static_cast<size_t>(slot)] != 0u) continue;
            next_evict_hand_ = (slot + 1) % capacity_slots_;
            return detach_and_reserve_slot(slot);
        }
        return -1; // All Tier-1 slots pinned!
    }

    // Lever #1a: Reserve an unmapped slot respecting per-layer pinned quota so pinned vs pageable
    // Tier-1 slots distribute evenly across all layers at boot (`OPTC_M5_ROUND_ROBIN_PIN=1`).
    int reserve_unmapped_slot_for_layer(int layer) noexcept {
        poll_deferred_unpins();
        if (!is_allocated() || capacity_slots_ <= 0) return -1;
        if (!m5_round_robin_pin_enabled() ||
            cuda_pinned_slots_ <= 0 || cuda_pinned_slots_ >= capacity_slots_ ||
            layer < 0 || layer >= shape_.num_layers) {
            return reserve_unmapped_slot();
        }
        const int quota = layer_pin_quota(layer);
        const bool want_pinned = (layer_pinned_count_[static_cast<size_t>(layer)] < quota);

        auto find_free_in_range = [&](int beg, int end, int& hand) -> int {
            const int len = end - beg;
            if (len <= 0) return -1;
            if (hand < beg || hand >= end) hand = beg;
            for (int probe = 0; probe < len; ++probe) {
                const int slot = beg + ((hand - beg + probe) % len);
                if (slot_pin_count_[static_cast<size_t>(slot)] == 0u &&
                    slot_to_layer_[static_cast<size_t>(slot)] < 0) {
                    hand = beg + ((slot - beg + 1) % len);
                    return detach_and_reserve_slot(slot);
                }
            }
            return -1;
        };

        int slot = -1;
        if (want_pinned) {
            slot = find_free_in_range(0, cuda_pinned_slots_, next_pinned_hand_);
            if (slot < 0) slot = find_free_in_range(cuda_pinned_slots_, capacity_slots_, next_pageable_hand_);
        } else {
            slot = find_free_in_range(cuda_pinned_slots_, capacity_slots_, next_pageable_hand_);
            if (slot < 0) slot = find_free_in_range(0, cuda_pinned_slots_, next_pinned_hand_);
        }
        if (slot >= 0) return slot;
        return reserve_unmapped_slot();
    }

    // Publish `(layer, expert_id)` into a previously reserved slot AFTER I/O succeeds (keeps pin!).
    bool commit_reserved_slot(int slot, int layer, int expert_id) noexcept {
        if (!is_allocated() || slot < 0 || slot >= capacity_slots_ ||
            layer < 0 || layer >= shape_.num_layers ||
            expert_id < 0 || expert_id >= shape_.num_experts) {
            return false;
        }
        const int prev_l = slot_to_layer_[static_cast<size_t>(slot)];
        if (prev_l >= 0 && is_slot_cuda_pinned(slot) && prev_l < static_cast<int>(layer_pinned_count_.size())) {
            --layer_pinned_count_[static_cast<size_t>(prev_l)];
        }
        slot_to_layer_[static_cast<size_t>(slot)]  = layer;
        slot_to_expert_[static_cast<size_t>(slot)] = expert_id;
        expert_to_slot_[static_cast<size_t>(layer) * static_cast<size_t>(shape_.num_experts) +
                        static_cast<size_t>(expert_id)] = slot;
        if (is_slot_cuda_pinned(slot) && layer < static_cast<int>(layer_pinned_count_.size())) {
            ++layer_pinned_count_[static_cast<size_t>(layer)];
        }
        return true;
    }

    // Exclusively detach an unpinned slot for an in-place lossless bidirectional VRAM<->RAM swap.
    // Drains any deferred unpin specifically holding `slot`, failing safely if another active DMA/swap pins it.
    bool detach_slot_for_swap(int slot) noexcept {
        if (!is_allocated() || slot < 0 || slot >= capacity_slots_) return false;
        if (slot_pin_count_[static_cast<size_t>(slot)] != 0u) {
            drain_deferred_unpins_for_slot(slot);
        }
        if (slot_pin_count_[static_cast<size_t>(slot)] != 0u) return false;
        (void)detach_and_reserve_slot(slot);
        return true;
    }

    // Roll back a detached swap slot (before DMA overwrite!) by restoring its original mapping and unpinning.
    void restore_detached_slot(int slot, int layer, int expert_id) noexcept {
        if (slot < 0 || slot >= capacity_slots_) return;
        const int prev_l = slot_to_layer_[static_cast<size_t>(slot)];
        if (prev_l >= 0 && is_slot_cuda_pinned(slot) && prev_l < static_cast<int>(layer_pinned_count_.size())) {
            --layer_pinned_count_[static_cast<size_t>(prev_l)];
        }
        if (layer >= 0 && layer < shape_.num_layers && expert_id >= 0 && expert_id < shape_.num_experts) {
            slot_to_layer_[static_cast<size_t>(slot)]  = layer;
            slot_to_expert_[static_cast<size_t>(slot)] = expert_id;
            expert_to_slot_[static_cast<size_t>(layer) * static_cast<size_t>(shape_.num_experts) +
                            static_cast<size_t>(expert_id)] = slot;
            if (is_slot_cuda_pinned(slot) && layer < static_cast<int>(layer_pinned_count_.size())) {
                ++layer_pinned_count_[static_cast<size_t>(layer)];
            }
        } else {
            slot_to_layer_[static_cast<size_t>(slot)]  = -1;
            slot_to_expert_[static_cast<size_t>(slot)] = -1;
        }
        unpin_slot(slot);
    }

    // Roll back a reserved slot on NVMe read failure (unpins and leaves slot cleanly unmapped).
    void abort_reserved_slot(int slot) noexcept {
        if (slot < 0 || slot >= capacity_slots_) return;
        const int prev_l = slot_to_layer_[static_cast<size_t>(slot)];
        if (prev_l >= 0 && is_slot_cuda_pinned(slot) && prev_l < static_cast<int>(layer_pinned_count_.size())) {
            --layer_pinned_count_[static_cast<size_t>(prev_l)];
        }
        slot_to_layer_[static_cast<size_t>(slot)]  = -1;
        slot_to_expert_[static_cast<size_t>(slot)] = -1;
        unpin_slot(slot);
    }

    // Lever #1a: Find the coldest unpinned (`pin_count == 0`) CUDA-pinned Tier-1 slot in `layer`
    // whose Zipf score is `<= max_score` (and not in `exclude_experts`), so warm VRAM victims prefer
    // pinned Tier-1 slots while the coldest 25% tail lazily migrates to pageable RAM!
    int find_coldest_pinned_slot(
        int layer,
        const ZipfExpertTracker& tracker,
        float max_score,
        const int32_t* exclude_experts = nullptr,
        int num_exclude = 0
    ) const noexcept {
        poll_deferred_unpins();
        if (!is_allocated() || cuda_pinned_slots_ <= 0 || layer < 0 || layer >= shape_.num_layers) return -1;
        const size_t lbase = static_cast<size_t>(layer) * static_cast<size_t>(shape_.num_experts);
        int best_slot = -1;
        float best_sc = std::numeric_limits<float>::infinity();
        uint64_t best_step = (std::numeric_limits<uint64_t>::max)();
        int best_e = (std::numeric_limits<int>::max)();

        for (int e = 0; e < shape_.num_experts; ++e) {
            const int s = expert_to_slot_[lbase + static_cast<size_t>(e)];
            if (s < 0 || !is_slot_cuda_pinned(s) || slot_pin_count_[static_cast<size_t>(s)] != 0u) continue;
            bool excluded = false;
            for (int x = 0; x < num_exclude; ++x) {
                if (exclude_experts[x] == e) { excluded = true; break; }
            }
            if (excluded) continue;
            const float sc = tracker.score(layer, e);
            if (sc > max_score) continue;
            const uint64_t ls = tracker.last_step(layer, e);
            if (best_slot < 0 || sc < best_sc ||
                (sc == best_sc && (ls < best_step || (ls == best_step && e < best_e)))) {
                best_slot = s;
                best_sc   = sc;
                best_step = ls;
                best_e    = e;
            }
        }
        return best_slot;
    }

    // Lever #1a: Atomically swap slab payloads and metadata between two unpinned (`pin_count == 0`)
    // Tier-1 slots (zero heap allocation via L1-resident 16 KiB swap tile).
    bool swap_slots_host(int slot_a, int slot_b) noexcept {
        poll_deferred_unpins();
        if (!is_allocated() || slot_a < 0 || slot_a >= capacity_slots_ ||
            slot_b < 0 || slot_b >= capacity_slots_ || slot_a == slot_b) {
            return false;
        }
        if (slot_pin_count_[static_cast<size_t>(slot_a)] != 0u ||
            slot_pin_count_[static_cast<size_t>(slot_b)] != 0u) {
            return false;
        }
        uint8_t* pa = slot_ptr(slot_a);
        uint8_t* pb = slot_ptr(slot_b);
        if (pa == nullptr || pb == nullptr) return false;

        constexpr size_t kTileBytes = 16384u;
        uint8_t tile[kTileBytes];
        size_t rem = static_cast<size_t>(layout_.slab_bytes);
        size_t off = 0;
        while (rem > 0) {
            const size_t n = (std::min)(rem, kTileBytes);
            std::memcpy(tile, pa + off, n);
            std::memcpy(pa + off, pb + off, n);
            std::memcpy(pb + off, tile, n);
            off += n;
            rem -= n;
        }

        const int la = slot_to_layer_[static_cast<size_t>(slot_a)];
        const int ea = slot_to_expert_[static_cast<size_t>(slot_a)];
        const int lb = slot_to_layer_[static_cast<size_t>(slot_b)];
        const int eb = slot_to_expert_[static_cast<size_t>(slot_b)];
        const bool pin_a = is_slot_cuda_pinned(slot_a);
        const bool pin_b = is_slot_cuda_pinned(slot_b);

        if (la >= 0 && pin_a) --layer_pinned_count_[static_cast<size_t>(la)];
        if (lb >= 0 && pin_b) --layer_pinned_count_[static_cast<size_t>(lb)];

        slot_to_layer_[static_cast<size_t>(slot_a)]  = lb;
        slot_to_expert_[static_cast<size_t>(slot_a)] = eb;
        slot_to_layer_[static_cast<size_t>(slot_b)]  = la;
        slot_to_expert_[static_cast<size_t>(slot_b)] = ea;

        if (la >= 0 && ea >= 0) {
            expert_to_slot_[static_cast<size_t>(la) * static_cast<size_t>(shape_.num_experts) +
                            static_cast<size_t>(ea)] = slot_b;
            if (pin_b) ++layer_pinned_count_[static_cast<size_t>(la)];
        }
        if (lb >= 0 && eb >= 0) {
            expert_to_slot_[static_cast<size_t>(lb) * static_cast<size_t>(shape_.num_experts) +
                            static_cast<size_t>(eb)] = slot_a;
            if (pin_a) ++layer_pinned_count_[static_cast<size_t>(lb)];
        }
        return true;
    }

    // Convenience: bind `(layer, expert_id)` to an existing or newly allocated unpinned slot.
    // Distributes pinned vs pageable slots evenly per layer when `OPTC_M5_ROUND_ROBIN_PIN=1`.
    // Returns `nullptr` if all slots are pinned!
    uint8_t* bind_or_alloc_slot(int layer, int expert_id, int* out_slot = nullptr) noexcept {
        if (!is_allocated() || layer < 0 || layer >= shape_.num_layers ||
            expert_id < 0 || expert_id >= shape_.num_experts) {
            return nullptr;
        }
        const int existing = find_slot(layer, expert_id);
        if (existing >= 0) {
            if (out_slot) *out_slot = existing;
            return slot_ptr(existing);
        }
        const int slot = reserve_unmapped_slot_for_layer(layer);
        if (slot < 0) return nullptr;
        commit_reserved_slot(slot, layer, expert_id);
        unpin_slot(slot);
        if (out_slot) *out_slot = slot;
        return slot_ptr(slot);
    }

    void layer_availability_mask(int layer, uint8_t* out_avail) const noexcept {
        if (!is_allocated() || layer < 0 || layer >= shape_.num_layers || out_avail == nullptr) return;
        const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(shape_.num_experts);
        for (int e = 0; e < shape_.num_experts; ++e) {
            out_avail[e] = (expert_to_slot_[base + static_cast<size_t>(e)] >= 0) ? 1u : 0u;
        }
    }

private:
    struct Chunk {
        uint8_t* raw_ptr     = nullptr;
        uint8_t* aligned_ptr = nullptr;
        size_t   bytes       = 0;
        int      num_slots   = 0;
        bool     pinned      = false;
    };

    struct DeferredEventUnpin {
        cudaEvent_t      ev     = nullptr;
        std::vector<int> slots;
        bool             active = false;
    };

    void unpin_slot_internal(int slot) const noexcept {
        if (slot < 0 || slot >= capacity_slots_) return;
        uint32_t& c = slot_pin_count_[static_cast<size_t>(slot)];
        if (c > 0u) --c;
    }

    int detach_and_reserve_slot(int slot) noexcept {
        const int old_l = slot_to_layer_[static_cast<size_t>(slot)];
        const int old_e = slot_to_expert_[static_cast<size_t>(slot)];
        if (old_l >= 0 && old_e >= 0) {
            expert_to_slot_[static_cast<size_t>(old_l) * static_cast<size_t>(shape_.num_experts) +
                            static_cast<size_t>(old_e)] = -1;
            if (is_slot_cuda_pinned(slot) && old_l < static_cast<int>(layer_pinned_count_.size())) {
                --layer_pinned_count_[static_cast<size_t>(old_l)];
            }
        }
        slot_to_layer_[static_cast<size_t>(slot)]  = -1;
        slot_to_expert_[static_cast<size_t>(slot)] = -1;
        slot_pin_count_[static_cast<size_t>(slot)] = 1u;
        return slot;
    }

    TieredMoeShape        shape_{};
    ExpertSlotLayout      layout_{};
    std::vector<Chunk>    chunks_;
    int                   slabs_per_chunk_    = 0;
    int                   cuda_pinned_slots_  = 0;
    size_t                cuda_pinned_bytes_  = 0;
    bool                  chunked_mode_       = false;
    size_t                total_bytes_        = 0;
    int                   capacity_slots_     = 0;
    int                   next_evict_hand_    = 0;
    int                   next_pinned_hand_   = 0;
    int                   next_pageable_hand_ = 0;
    std::vector<int32_t>  expert_to_slot_;
    std::vector<int32_t>  slot_to_layer_;
    std::vector<int32_t>  slot_to_expert_;
    std::vector<int>      layer_pinned_count_;
    mutable std::vector<uint32_t>           slot_pin_count_;
    mutable std::vector<DeferredEventUnpin> deferred_unpins_;
};

// ============================================================================
// 7. Tier 0 — VRAM Hot-Expert Pool + Prompt-Buffer Lending + Verify-Time Async Swap
// ============================================================================
enum class SlotState : uint8_t {
    EMPTY        = 0,
    RESIDENT     = 1,
    SWAPPING_IN  = 2, // Async H2D in flight on `st_swap`; MUST NOT be read by compute or evicted!
    LENT_PREFILL = 3, // Temporarily lent as prompt-buffer VRAM scratch during prefill!
};

struct ColdScratchHint {
    int            expert_id  = -1;
    const uint8_t* d_slab_ptr = nullptr;
};

struct PendingSwapRecord {
    int                   layer          = -1;
    int                   vram_slot      = -1;
    int                   promote_id     = -1;
    int                   evict_id       = -1;
    Tier1HostExpertStore* src_tier1      = nullptr;
    int                   src_tier1_slot = -1;
    int                   bidir_stage    = -1;    // >= 0 when lossless bidirectional swap owns a GPU staging slab
    bool                  bidirectional  = false; // true => on commit, publish `evict_id` into `src_tier1_slot`!
    cudaEvent_t           ev_comp_done   = nullptr;
    cudaEvent_t           ev_swap_done   = nullptr;
    bool                  active         = false;
};

struct LentPrefillBuffer {
    void*  dev_ptr    = nullptr;
    size_t byte_size  = 0;
    int    layer      = -1;
    int    slot_begin = 0;
    int    slot_count = 0;
    bool   active() const noexcept { return dev_ptr != nullptr && byte_size > 0 && slot_count > 0; }
};

class Tier0VramExpertPool {
public:
    static constexpr int kMaxInflightSwaps = 16;
    static constexpr int kMaxBidirStages   = 2; // 2 slabs (~6.8 MiB for MiniMax-M2.7) for lossless 2-Tier VRAM<->RAM swap!

    Tier0VramExpertPool() = default;
    ~Tier0VramExpertPool() { release(); }

    Tier0VramExpertPool(const Tier0VramExpertPool&) = delete;
    Tier0VramExpertPool& operator=(const Tier0VramExpertPool&) = delete;

    // Initialize pool metadata (and optionally GPU VRAM when `allocate_gpu == true`).
    bool allocate(
        const TieredMoeShape& shape,
        const ExpertSlotLayout& layout,
        int slots_per_layer,
        int cold_scratch_slots = 16,
        bool allocate_gpu = true
    ) {
        release();
        if (!shape.valid() || layout.slab_bytes == 0 || slots_per_layer < 0 || cold_scratch_slots < 0) {
            return false;
        }
        const int need_stage_slots = (allocate_gpu && slots_per_layer > 0 && slots_per_layer < shape.num_experts)
            ? kMaxBidirStages
            : 0;
        size_t total_hot_slots = 0, total_exp = 0;
        if (!checked_mul_size(static_cast<size_t>(shape.num_layers), static_cast<size_t>(slots_per_layer), total_hot_slots) ||
            !checked_mul_size(total_hot_slots, static_cast<size_t>(layout.slab_bytes), hot_pool_bytes_) ||
            !checked_mul_size(static_cast<size_t>(cold_scratch_slots), static_cast<size_t>(layout.slab_bytes), cold_scratch_bytes_) ||
            !checked_mul_size(static_cast<size_t>(need_stage_slots), static_cast<size_t>(layout.slab_bytes), swap_stage_bytes_) ||
            !checked_mul_size(static_cast<size_t>(shape.num_layers), static_cast<size_t>(shape.num_experts), total_exp)) {
            release();
            return false;
        }

        shape_              = shape;
        layout_             = layout;
        slots_per_layer_    = slots_per_layer;
        cold_scratch_slots_ = cold_scratch_slots;

        if (allocate_gpu) {
            if (hot_pool_bytes_ > 0) {
                if (cudaMalloc(&d_hot_pool_, hot_pool_bytes_) != cudaSuccess) {
                    release();
                    return false;
                }
            }
            if (cold_scratch_bytes_ > 0) {
                if (cudaMalloc(&d_cold_scratch_, cold_scratch_bytes_) != cudaSuccess) {
                    release();
                    return false;
                }
            }
            if (swap_stage_bytes_ > 0) {
                if (cudaMalloc(&d_swap_stage_, swap_stage_bytes_) != cudaSuccess) {
                    release();
                    return false;
                }
            }
            if (cudaStreamCreateWithFlags(&st_swap_, cudaStreamNonBlocking) != cudaSuccess) {
                release();
                return false;
            }
            for (int i = 0; i < kMaxInflightSwaps; ++i) {
                if (cudaEventCreateWithFlags(&swaps_[i].ev_comp_done, cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&swaps_[i].ev_swap_done, cudaEventDisableTiming) != cudaSuccess) {
                    release();
                    return false;
                }
            }
            gpu_allocated_ = true;
        }

        for (int s = 0; s < kMaxBidirStages; ++s) bidir_stage_busy_[static_cast<size_t>(s)] = false;
        expert_to_slot_.assign(total_exp, -1);
        slot_to_expert_.assign(total_hot_slots, -1);
        slot_state_.assign(total_hot_slots, SlotState::EMPTY);
        active_slots_per_layer_.assign(static_cast<size_t>(shape_.num_layers), slots_per_layer_);
        tracker_.init(shape_.num_layers, shape_.num_experts);
        initialized_ = true;
        return true;
    }

    // Strict 0 B VRAM leak cleanup: unconditionally drains `st_swap_`, unpins any Tier-1 swap
    // sources, and destroys/frees every non-null GPU resource (safe even after partial allocate()!).
    void release() noexcept {
        if (st_swap_ != nullptr) {
            (void)flush_swaps();
            (void)cudaStreamSynchronize(st_swap_);
        } else {
            // Release any CPU-mode pending swap pins cleanly
            for (int i = 0; i < kMaxInflightSwaps; ++i) {
                if (swaps_[i].active) {
                    release_swap_pin(swaps_[i]);
                    swaps_[i].active = false;
                }
            }
        }
        for (int i = 0; i < kMaxInflightSwaps; ++i) {
            if (swaps_[i].ev_comp_done != nullptr) {
                (void)cudaEventDestroy(swaps_[i].ev_comp_done);
                swaps_[i].ev_comp_done = nullptr;
            }
            if (swaps_[i].ev_swap_done != nullptr) {
                (void)cudaEventDestroy(swaps_[i].ev_swap_done);
                swaps_[i].ev_swap_done = nullptr;
            }
            swaps_[i].bidir_stage   = -1;
            swaps_[i].bidirectional = false;
            swaps_[i].active        = false;
        }
        for (int s = 0; s < kMaxBidirStages; ++s) bidir_stage_busy_[static_cast<size_t>(s)] = false;
        if (st_swap_ != nullptr) {
            (void)cudaStreamDestroy(st_swap_);
            st_swap_ = nullptr;
        }
        if (d_swap_stage_ != nullptr) {
            (void)cudaFree(d_swap_stage_);
            d_swap_stage_ = nullptr;
        }
        if (d_hot_pool_ != nullptr) {
            (void)cudaFree(d_hot_pool_);
            d_hot_pool_ = nullptr;
        }
        if (d_cold_scratch_ != nullptr) {
            (void)cudaFree(d_cold_scratch_);
            d_cold_scratch_ = nullptr;
        }
        gpu_allocated_         = false;
        initialized_           = false;
        hot_pool_bytes_        = 0;
        cold_scratch_bytes_    = 0;
        swap_stage_bytes_      = 0;
        slots_per_layer_       = 0;
        cold_scratch_slots_    = 0;
        swaps_scheduled_       = 0;
        swaps_committed_       = 0;
        bidir_swaps_committed_ = 0;
        tier1_pin_migrations_  = 0;
        expert_to_slot_.clear();
        slot_to_expert_.clear();
        slot_state_.clear();
        active_slots_per_layer_.clear();
    }

    // Reset per-conversation state without leaking or reallocating VRAM (drains in-flight swaps cleanly).
    void reset_conversation(bool clear_resident_mappings = false) noexcept {
        if (gpu_allocated_) {
            (void)flush_swaps();
        } else {
            (void)flush_swaps();
        }
        tracker_.reset_conversation();
        if (clear_resident_mappings) {
            std::fill(expert_to_slot_.begin(), expert_to_slot_.end(), -1);
            for (size_t i = 0; i < slot_to_expert_.size(); ++i) {
                if (slot_state_[i] != SlotState::LENT_PREFILL) {
                    slot_to_expert_[i] = -1;
                    slot_state_[i]     = SlotState::EMPTY;
                }
            }
        }
    }

    bool is_initialized() const noexcept { return initialized_; }
    bool is_gpu_allocated() const noexcept { return gpu_allocated_; }
    int  slots_per_layer() const noexcept { return slots_per_layer_; }
    int  active_slots(int layer) const noexcept {
        return (layer >= 0 && layer < shape_.num_layers) ? active_slots_per_layer_[static_cast<size_t>(layer)] : 0;
    }
    int  cold_scratch_slots() const noexcept { return cold_scratch_slots_; }
    size_t vram_bytes() const noexcept { return hot_pool_bytes_ + cold_scratch_bytes_ + swap_stage_bytes_; }

    uint8_t* layer_pool_ptr(int layer) noexcept {
        if (!gpu_allocated_ || d_hot_pool_ == nullptr || layer < 0 || layer >= shape_.num_layers) return nullptr;
        return static_cast<uint8_t*>(d_hot_pool_) +
               static_cast<size_t>(layer) * static_cast<size_t>(slots_per_layer_) * static_cast<size_t>(layout_.slab_bytes);
    }

    const uint8_t* layer_pool_ptr(int layer) const noexcept {
        if (!gpu_allocated_ || d_hot_pool_ == nullptr || layer < 0 || layer >= shape_.num_layers) return nullptr;
        return static_cast<const uint8_t*>(d_hot_pool_) +
               static_cast<size_t>(layer) * static_cast<size_t>(slots_per_layer_) * static_cast<size_t>(layout_.slab_bytes);
    }

    uint8_t* cold_scratch_slot_ptr(int scratch_idx) noexcept {
        if (!gpu_allocated_ || d_cold_scratch_ == nullptr || scratch_idx < 0 || scratch_idx >= cold_scratch_slots_) {
            return nullptr;
        }
        return static_cast<uint8_t*>(d_cold_scratch_) +
               static_cast<size_t>(scratch_idx) * static_cast<size_t>(layout_.slab_bytes);
    }

    uint8_t* cold_scratch_base() noexcept { return static_cast<uint8_t*>(d_cold_scratch_); }

    cudaStream_t swap_stream() const noexcept { return st_swap_; }
    ZipfExpertTracker& tracker() noexcept { return tracker_; }
    const ZipfExpertTracker& tracker() const noexcept { return tracker_; }

    int lookup_hot_slot(int layer, int expert_id) const noexcept {
        if (!initialized_ || layer < 0 || layer >= shape_.num_layers ||
            expert_id < 0 || expert_id >= shape_.num_experts) {
            return -1;
        }
        const int s = expert_to_slot_[static_cast<size_t>(layer) * static_cast<size_t>(shape_.num_experts) +
                                      static_cast<size_t>(expert_id)];
        if (s < 0 || s >= active_slots_per_layer_[static_cast<size_t>(layer)]) return -1;
        const size_t gslot = static_cast<size_t>(layer) * static_cast<size_t>(slots_per_layer_) + static_cast<size_t>(s);
        return (slot_state_[gslot] == SlotState::RESIDENT) ? s : -1;
    }

    SlotState get_slot_state(int layer, int slot) const noexcept {
        if (!initialized_ || layer < 0 || layer >= shape_.num_layers || slot < 0 || slot >= slots_per_layer_) {
            return SlotState::EMPTY;
        }
        return slot_state_[static_cast<size_t>(layer) * static_cast<size_t>(slots_per_layer_) + static_cast<size_t>(slot)];
    }

    // Synchronous initial preload of `expert_id` into VRAM `slot`.
    // Validates `host_slab != nullptr` and rejects duplicate resident/swapping `expert_id` BEFORE
    // modifying existing slot state!
    bool preload_expert_sync(int layer, int expert_id, int slot, const uint8_t* host_slab) noexcept {
        if (!initialized_ || layer < 0 || layer >= shape_.num_layers ||
            expert_id < 0 || expert_id >= shape_.num_experts ||
            slot < 0 || slot >= active_slots_per_layer_[static_cast<size_t>(layer)]) {
            return false;
        }
        if (gpu_allocated_ && host_slab == nullptr) {
            return false;
        }
        const size_t lbase_exp = static_cast<size_t>(layer) * static_cast<size_t>(shape_.num_experts);
        const size_t gslot     = static_cast<size_t>(layer) * static_cast<size_t>(slots_per_layer_) + static_cast<size_t>(slot);
        if (slot_state_[gslot] == SlotState::SWAPPING_IN || slot_state_[gslot] == SlotState::LENT_PREFILL) {
            return false;
        }
        // Reject duplicate mapping into a different slot or while expert is swapping in
        const int cur_slot = expert_to_slot_[lbase_exp + static_cast<size_t>(expert_id)];
        if (cur_slot >= 0 && cur_slot != slot) {
            return false;
        }
        for (int i = 0; i < kMaxInflightSwaps; ++i) {
            if (swaps_[i].active && swaps_[i].layer == layer && swaps_[i].promote_id == expert_id) {
                return false;
            }
        }

        if (gpu_allocated_) {
            uint8_t* dst = layer_pool_ptr(layer) + static_cast<size_t>(slot) * static_cast<size_t>(layout_.slab_bytes);
            if (cudaMemcpy(dst, host_slab, static_cast<size_t>(layout_.slab_bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
                return false;
            }
        }

        const int prev_e = slot_to_expert_[gslot];
        if (prev_e >= 0 && prev_e != expert_id) {
            expert_to_slot_[lbase_exp + static_cast<size_t>(prev_e)] = -1;
        }
        slot_to_expert_[gslot] = expert_id;
        slot_state_[gslot]     = SlotState::RESIDENT;
        expert_to_slot_[lbase_exp + static_cast<size_t>(expert_id)] = slot;
        return true;
    }

    // Prompt-Buffer VRAM Lending (0 B extra cudaMalloc, 0 B leak on reclaim!)
    LentPrefillBuffer lend_slots_for_prefill(int layer, int lend_count) noexcept {
        LentPrefillBuffer res{};
        if (!initialized_ || layer < 0 || layer >= shape_.num_layers || lend_count <= 0) return res;
        const int cur_active = active_slots_per_layer_[static_cast<size_t>(layer)];
        if (lend_count > cur_active) return res;

        const int beg = cur_active - lend_count;
        const size_t lbase_slot = static_cast<size_t>(layer) * static_cast<size_t>(slots_per_layer_);
        for (int s = beg; s < cur_active; ++s) {
            if (slot_state_[lbase_slot + static_cast<size_t>(s)] == SlotState::SWAPPING_IN) {
                return res;
            }
        }

        const size_t lbase_exp = static_cast<size_t>(layer) * static_cast<size_t>(shape_.num_experts);
        for (int s = beg; s < cur_active; ++s) {
            const size_t gs = lbase_slot + static_cast<size_t>(s);
            const int ev = slot_to_expert_[gs];
            if (ev >= 0) {
                expert_to_slot_[lbase_exp + static_cast<size_t>(ev)] = -1;
                slot_to_expert_[gs] = -1;
            }
            slot_state_[gs] = SlotState::LENT_PREFILL;
        }
        active_slots_per_layer_[static_cast<size_t>(layer)] = beg;

        res.layer      = layer;
        res.slot_begin = beg;
        res.slot_count = lend_count;
        res.byte_size  = static_cast<size_t>(lend_count) * static_cast<size_t>(layout_.slab_bytes);
        if (gpu_allocated_) {
            res.dev_ptr = layer_pool_ptr(layer) + static_cast<size_t>(beg) * static_cast<size_t>(layout_.slab_bytes);
        } else {
            res.dev_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000ULL + static_cast<uintptr_t>(beg) * 4096ULL));
        }
        return res;
    }

    bool reclaim_lent_slots(LentPrefillBuffer& buf) noexcept {
        if (!initialized_ || !buf.active() || buf.layer < 0 || buf.layer >= shape_.num_layers) return false;
        const int layer = buf.layer;
        if (buf.slot_begin != active_slots_per_layer_[static_cast<size_t>(layer)]) return false;
        const size_t lbase_slot = static_cast<size_t>(layer) * static_cast<size_t>(slots_per_layer_);
        for (int s = buf.slot_begin; s < buf.slot_begin + buf.slot_count; ++s) {
            slot_state_[lbase_slot + static_cast<size_t>(s)]     = SlotState::EMPTY;
            slot_to_expert_[lbase_slot + static_cast<size_t>(s)] = -1;
        }
        active_slots_per_layer_[static_cast<size_t>(layer)] = buf.slot_begin + buf.slot_count;
        buf = LentPrefillBuffer{};
        return true;
    }

    // Verify-Time Race-Free Async Bit-Exact Slot Swap (3-Phase Protocol + Lossless 2-Tier Bidirectional Swap!)
    // - When `cur_victim` is NOT mirrored in `pin_owner` and `allow_bidirectional && m5_2tier_zipf_enabled()`:
    //     Performs a lossless bidirectional VRAM<->RAM swap (writing `cur_victim` into `pin_t1_slot` via D2H
    //     and promoting `prop.promote_id` into `prop.vram_slot`) -> ZERO data loss, ZERO NVMe faults!
    // - When `d_promoted_in_vram != nullptr` (e.g. `promote_id` was already streamed into `d_cold_scratch_`
    //   during this layer's forward pass):
    //     Copies `cur_victim -> d_swap_stage_` (D2D ~2 us) and `d_promoted_in_vram -> VRAM[v_slot]` (D2D ~2 us)
    //     on `st_compute`, then D2H `d_swap_stage_ -> RAM[pin_t1_slot]` (~125 us on idle D2H duplex lane!) ->
    //     ZERO extra H2D traffic!
    bool schedule_async_swap(
        const SwapProposal& prop,
        const uint8_t* pinned_host_slab,
        cudaStream_t st_compute,
        Tier1HostExpertStore* pin_owner = nullptr,
        int pin_t1_slot = -1,
        bool allow_bidirectional = true,
        const uint8_t* d_promoted_in_vram = nullptr
    ) noexcept {
        if (!initialized_ || prop.layer < 0 || prop.layer >= shape_.num_layers ||
            prop.promote_id < 0 || prop.promote_id >= shape_.num_experts ||
            prop.vram_slot < 0 || prop.vram_slot >= active_slots_per_layer_[static_cast<size_t>(prop.layer)]) {
            return false;
        }
        if (gpu_allocated_ && pinned_host_slab == nullptr && d_promoted_in_vram == nullptr) return false;

        const size_t lbase_exp  = static_cast<size_t>(prop.layer) * static_cast<size_t>(shape_.num_experts);
        const size_t lbase_slot = static_cast<size_t>(prop.layer) * static_cast<size_t>(slots_per_layer_);
        const size_t gslot      = lbase_slot + static_cast<size_t>(prop.vram_slot);

        if (expert_to_slot_[lbase_exp + static_cast<size_t>(prop.promote_id)] >= 0) return false;
        if (slot_state_[gslot] == SlotState::SWAPPING_IN || slot_state_[gslot] == SlotState::LENT_PREFILL) {
            return false;
        }
        for (int i = 0; i < kMaxInflightSwaps; ++i) {
            if (swaps_[i].active && swaps_[i].layer == prop.layer &&
                (swaps_[i].promote_id == prop.promote_id || swaps_[i].evict_id == prop.promote_id)) {
                return false;
            }
        }

        int rec_idx = -1;
        for (int i = 0; i < kMaxInflightSwaps; ++i) {
            if (!swaps_[i].active) { rec_idx = i; break; }
        }
        if (rec_idx < 0) return false;

        const int cur_victim = slot_to_expert_[gslot];
        const bool need_bidir = allow_bidirectional &&
                                m5_2tier_zipf_enabled() &&
                                (cur_victim >= 0) &&
                                (pin_owner != nullptr) &&
                                (pin_t1_slot >= 0) &&
                                (pin_owner->find_slot(prop.layer, cur_victim) < 0);

        int stage_idx = -1;
        if (need_bidir) {
            if (gpu_allocated_) {
                if (d_swap_stage_ == nullptr) return false;
                for (int s = 0; s < kMaxBidirStages; ++s) {
                    if (!bidir_stage_busy_[static_cast<size_t>(s)]) { stage_idx = s; break; }
                }
                if (stage_idx < 0) return false;
            }
            // Exclusively detach `pin_t1_slot` (requires pin_count == 0 so no active DMA/CPU read races with D2H!)
            if (!pin_owner->detach_slot_for_swap(pin_t1_slot)) return false;
            if (gpu_allocated_) bidir_stage_busy_[static_cast<size_t>(stage_idx)] = true;
        } else if (pin_owner != nullptr && pin_t1_slot >= 0 && d_promoted_in_vram == nullptr) {
            // Pin Tier-1 source slab BEFORE launching H2D so Tier-2 eviction cannot overwrite it!
            if (!pin_owner->pin_slot(pin_t1_slot)) return false;
        }

        const SlotState prev_state = slot_state_[gslot];
        if (cur_victim >= 0) {
            expert_to_slot_[lbase_exp + static_cast<size_t>(cur_victim)] = -1;
        }
        slot_to_expert_[gslot] = -1;
        slot_state_[gslot]     = SlotState::SWAPPING_IN;

        PendingSwapRecord& rec = swaps_[rec_idx];
        rec.layer          = prop.layer;
        rec.vram_slot      = prop.vram_slot;
        rec.promote_id     = prop.promote_id;
        rec.evict_id       = cur_victim;
        rec.src_tier1      = (need_bidir || d_promoted_in_vram == nullptr) ? pin_owner : nullptr;
        rec.src_tier1_slot = (need_bidir || d_promoted_in_vram == nullptr) ? pin_t1_slot : -1;
        rec.bidir_stage    = stage_idx;
        rec.bidirectional  = need_bidir;

        auto rollback_before_dma = [&]() noexcept {
            slot_state_[gslot]     = prev_state;
            slot_to_expert_[gslot] = cur_victim;
            if (cur_victim >= 0) {
                expert_to_slot_[lbase_exp + static_cast<size_t>(cur_victim)] = prop.vram_slot;
            }
            if (need_bidir && pin_owner != nullptr && pin_t1_slot >= 0) {
                pin_owner->restore_detached_slot(pin_t1_slot, prop.layer, prop.promote_id);
                rec.src_tier1      = nullptr;
                rec.src_tier1_slot = -1;
            } else {
                release_swap_pin(rec);
            }
            release_bidir_stage(rec);
            rec.bidirectional = false;
        };

        auto rollback_after_dma = [&]() noexcept {
            (void)cudaStreamSynchronize(st_compute);
            (void)cudaStreamSynchronize(st_swap_);
            slot_state_[gslot]     = SlotState::EMPTY;
            slot_to_expert_[gslot] = -1;
            release_swap_pin(rec);
            release_bidir_stage(rec);
            rec.bidirectional = false;
        };

        if (gpu_allocated_) {
            uint8_t* d_vram_dst = layer_pool_ptr(prop.layer) +
                                  static_cast<size_t>(prop.vram_slot) * static_cast<size_t>(layout_.slab_bytes);
            const size_t slab_b = static_cast<size_t>(layout_.slab_bytes);

            if (need_bidir && d_promoted_in_vram != nullptr) {
                // Fast-Path Zero-Extra-H2D Lossless 2-Tier Swap:
                //   st_compute: d_stage <- VRAM[v_slot] (D2D ~2 us), VRAM[v_slot] <- d_cold_scratch (D2D ~2 us)
                //   st_swap_:   wait(ev_comp_done), RAM[r_slot] <- d_stage (D2H ~125 us on idle duplex lane!)
                uint8_t* d_stage = swap_stage_slot_ptr(stage_idx);
                uint8_t* h_ram_dst = pin_owner->slot_ptr(pin_t1_slot);
                if (d_stage == nullptr || h_ram_dst == nullptr) {
                    rollback_before_dma();
                    return false;
                }
                if (cudaMemcpyAsync(d_stage, d_vram_dst, slab_b, cudaMemcpyDeviceToDevice, st_compute) != cudaSuccess) {
                    rollback_before_dma();
                    return false;
                }
                if (cudaMemcpyAsync(d_vram_dst, d_promoted_in_vram, slab_b, cudaMemcpyDeviceToDevice, st_compute) != cudaSuccess ||
                    cudaEventRecord(rec.ev_comp_done, st_compute) != cudaSuccess ||
                    cudaStreamWaitEvent(st_swap_, rec.ev_comp_done, 0) != cudaSuccess ||
                    cudaMemcpyAsync(h_ram_dst, d_stage, slab_b, cudaMemcpyDeviceToHost, st_swap_) != cudaSuccess ||
                    cudaEventRecord(rec.ev_swap_done, st_swap_) != cudaSuccess) {
                    rollback_after_dma();
                    return false;
                }
            } else if (need_bidir) {
                // General Lossless 2-Tier Bidirectional Swap on `st_swap_`:
                //   wait(ev_comp_done) -> D2D(d_stage <- VRAM[v_slot]) -> H2D(VRAM[v_slot] <- RAM[r_slot]) ->
                //   D2H(RAM[r_slot] <- d_stage) -> record(ev_swap_done)
                uint8_t* d_stage = swap_stage_slot_ptr(stage_idx);
                uint8_t* h_ram_rw = pin_owner->slot_ptr(pin_t1_slot);
                if (d_stage == nullptr || h_ram_rw == nullptr) {
                    rollback_before_dma();
                    return false;
                }
                if (cudaEventRecord(rec.ev_comp_done, st_compute) != cudaSuccess ||
                    cudaStreamWaitEvent(st_swap_, rec.ev_comp_done, 0) != cudaSuccess) {
                    rollback_before_dma();
                    return false;
                }
                if (cudaMemcpyAsync(d_stage, d_vram_dst, slab_b, cudaMemcpyDeviceToDevice, st_swap_) != cudaSuccess ||
                    cudaMemcpyAsync(d_vram_dst, h_ram_rw, slab_b, cudaMemcpyHostToDevice, st_swap_) != cudaSuccess ||
                    cudaMemcpyAsync(h_ram_rw, d_stage, slab_b, cudaMemcpyDeviceToHost, st_swap_) != cudaSuccess ||
                    cudaEventRecord(rec.ev_swap_done, st_swap_) != cudaSuccess) {
                    rollback_after_dma();
                    return false;
                }
            } else if (d_promoted_in_vram != nullptr) {
                // 1-way Fast-Path D2D (victim already mirrored in RAM or slot was empty)
                if (cudaMemcpyAsync(d_vram_dst, d_promoted_in_vram, slab_b, cudaMemcpyDeviceToDevice, st_compute) != cudaSuccess) {
                    rollback_before_dma();
                    return false;
                }
                if (cudaEventRecord(rec.ev_swap_done, st_compute) != cudaSuccess) {
                    rollback_after_dma();
                    return false;
                }
            } else {
                // Legacy 1-way H2D (victim already mirrored in RAM, slot empty, or OPTC_M5_2TIER_ZIPF=0)
                if (cudaEventRecord(rec.ev_comp_done, st_compute) != cudaSuccess ||
                    cudaStreamWaitEvent(st_swap_, rec.ev_comp_done, 0) != cudaSuccess) {
                    rollback_before_dma();
                    return false;
                }
                if (cudaMemcpyAsync(d_vram_dst, pinned_host_slab, slab_b, cudaMemcpyHostToDevice, st_swap_) != cudaSuccess ||
                    cudaEventRecord(rec.ev_swap_done, st_swap_) != cudaSuccess) {
                    rollback_after_dma();
                    return false;
                }
            }
        }

        rec.active = true;
        ++swaps_scheduled_;
        return true;
    }

    // Non-blocking commit of all completed swaps at a safe verify / token boundary.
    int poll_and_commit_swaps() noexcept {
        int committed = 0;
        for (int i = 0; i < kMaxInflightSwaps; ++i) {
            PendingSwapRecord& rec = swaps_[i];
            if (!rec.active) continue;
            if (gpu_allocated_) {
                const cudaError_t q = cudaEventQuery(rec.ev_swap_done);
                if (q == cudaErrorNotReady) continue;
                if (q != cudaSuccess) {
                    (void)cudaStreamSynchronize(st_swap_);
                    abort_record_unlocked(rec);
                    continue;
                }
            }
            commit_record_unlocked(rec);
            ++committed;
        }
        return committed;
    }

    bool has_inflight_bidir_swap(int layer) const noexcept {
        for (int i = 0; i < kMaxInflightSwaps; ++i) {
            if (swaps_[i].active && swaps_[i].bidirectional && swaps_[i].layer == layer) return true;
        }
        return false;
    }

    // Blocking drain of in-flight swaps for a single `layer` only (0 us if already committed by poll!).
    int flush_layer_swaps(int layer) noexcept {
        int committed = 0;
        for (int i = 0; i < kMaxInflightSwaps; ++i) {
            PendingSwapRecord& rec = swaps_[i];
            if (!rec.active || rec.layer != layer) continue;
            if (gpu_allocated_) {
                if (cudaEventSynchronize(rec.ev_swap_done) != cudaSuccess) {
                    (void)cudaStreamSynchronize(st_swap_);
                    abort_record_unlocked(rec);
                    continue;
                }
            }
            commit_record_unlocked(rec);
            ++committed;
        }
        return committed;
    }

    // Blocking drain of all in-flight swaps (used on reset / release / deterministic verify barrier).
    int flush_swaps() noexcept {
        int committed = 0;
        for (int i = 0; i < kMaxInflightSwaps; ++i) {
            PendingSwapRecord& rec = swaps_[i];
            if (!rec.active) continue;
            if (gpu_allocated_) {
                if (cudaEventSynchronize(rec.ev_swap_done) != cudaSuccess) {
                    (void)cudaStreamSynchronize(st_swap_);
                    abort_record_unlocked(rec);
                    continue;
                }
            }
            commit_record_unlocked(rec);
            ++committed;
        }
        return committed;
    }

    // Propose & schedule up to `max_swaps` Zipf-driven verify-time swaps for `layer`.
    // Automatically pins/detaches Tier-1 slots and uses lossless bidirectional swaps when victims
    // are not mirrored in RAM (plus Zero-Extra-H2D D2D fast path when `scratch_hints` matches!).
    int schedule_zipf_verify_swaps(
        int layer,
        Tier1HostExpertStore& tier1,
        const int32_t* active_token_experts,
        int active_token_count,
        cudaStream_t st_compute,
        int max_swaps = 2,
        float hysteresis_ratio = 1.25f,
        float min_promote_score = 1.5f,
        const ColdScratchHint* scratch_hints = nullptr,
        int num_scratch_hints = 0
    ) {
        if (!initialized_ || layer < 0 || layer >= shape_.num_layers) return 0;
        const int act_slots = active_slots_per_layer_[static_cast<size_t>(layer)];
        if (act_slots <= 0) return 0;

        const size_t lbase_exp  = static_cast<size_t>(layer) * static_cast<size_t>(shape_.num_experts);
        const size_t lbase_slot = static_cast<size_t>(layer) * static_cast<size_t>(slots_per_layer_);

        std::vector<uint8_t> slot_locked(static_cast<size_t>(act_slots), 0u);
        for (int s = 0; s < act_slots; ++s) {
            if (slot_state_[lbase_slot + static_cast<size_t>(s)] == SlotState::SWAPPING_IN ||
                slot_state_[lbase_slot + static_cast<size_t>(s)] == SlotState::LENT_PREFILL) {
                slot_locked[static_cast<size_t>(s)] = 1u;
            }
        }
        for (int i = 0; i < active_token_count; ++i) {
            const int e = active_token_experts[i];
            if (e >= 0 && e < shape_.num_experts) {
                const int s = expert_to_slot_[lbase_exp + static_cast<size_t>(e)];
                if (s >= 0 && s < act_slots) slot_locked[static_cast<size_t>(s)] = 1u;
            }
        }

        std::vector<uint8_t> t1_avail(static_cast<size_t>(shape_.num_experts), 0u);
        tier1.layer_availability_mask(layer, t1_avail.data());

        const auto proposals = tracker_.select_verify_swaps(
            layer,
            expert_to_slot_.data() + lbase_exp,
            slot_to_expert_.data() + lbase_slot,
            slot_locked.data(),
            act_slots,
            t1_avail.data(),
            max_swaps,
            hysteresis_ratio,
            min_promote_score);

        const bool rr_pin_on = m5_round_robin_pin_enabled();
        std::vector<int32_t> excl_exps;
        if (rr_pin_on && !proposals.empty()) {
            excl_exps.reserve(static_cast<size_t>(active_token_count) + proposals.size());
            for (int i = 0; i < active_token_count; ++i) excl_exps.push_back(active_token_experts[i]);
            for (const auto& pp : proposals) excl_exps.push_back(pp.promote_id);
        }

        int launched = 0;
        for (const auto& p : proposals) {
            int t1_slot = tier1.find_slot(layer, p.promote_id);
            if (t1_slot < 0) continue;

            // Lever #1a: When a promoted cold expert lives in pageable Tier-1 RAM and we are doing a
            // lossless 2-Tier bidirectional swap (evicting a warmer VRAM victim `p.evict_id`), lazily
            // swap it with the coldest unpinned CUDA-pinned Tier-1 slot in this layer BEFORE DMA so:
            //   (1) `p.evict_id` lands in CUDA-pinned Tier-1 RAM,
            //   (2) the coldest 25% tail migrates to pageable RAM, and
            //   (3) `st_swap_` D2H targets CUDA-pinned memory!
            if (rr_pin_on && m5_2tier_zipf_enabled() &&
                !tier1.is_slot_cuda_pinned(t1_slot) &&
                p.evict_id >= 0 && tier1.find_slot(layer, p.evict_id) < 0) {
                tier1.drain_deferred_unpins_for_slot(t1_slot);
                const int cold_p = tier1.find_coldest_pinned_slot(
                    layer, tracker_, p.evict_ema, excl_exps.data(), static_cast<int>(excl_exps.size()));
                if (cold_p >= 0 && tier1.swap_slots_host(t1_slot, cold_p)) {
                    t1_slot = cold_p;
                    ++tier1_pin_migrations_;
                }
            }

            const uint8_t* hptr = tier1.slot_ptr(t1_slot);
            const uint8_t* d_hint = nullptr;
            if (scratch_hints != nullptr && num_scratch_hints > 0) {
                for (int h = 0; h < num_scratch_hints; ++h) {
                    if (scratch_hints[h].expert_id == p.promote_id) {
                        d_hint = scratch_hints[h].d_slab_ptr;
                        break;
                    }
                }
            }
            if (schedule_async_swap(p, hptr, st_compute, &tier1, t1_slot, /*allow_bidirectional=*/true, d_hint)) {
                ++launched;
            }
        }
        return launched;
    }

    // Lever #2: Prefill-Tracked Zipf Bulk Promotion (`OPTC_M5_PREFILL_ZIPF=1` default ON, `=0` rollback).
    // Uses exact prefill `tracker()` routing frequencies to bulk-swap top domain-hot cold experts into
    // VRAM at the end of prefill chunking, pipelining full-duplex PCIe H2D || D2H across `stream` and
    // `st_swap_` using `d_cold_scratch_` (0 extra VRAM allocs, 0-ULP bit-exact, 0 NVMe reads!).
    int promote_prefill_hot_experts(
        int layer_count,
        Tier1HostExpertStore& tier1,
        cudaStream_t stream,
        int max_swaps_per_layer = 32
    ) {
        if (!initialized_ || !m5_prefill_zipf_enabled() || layer_count <= 0) return 0;
        const int eff_max = m5_prefill_zipf_max_swaps_override(max_swaps_per_layer);
        if (eff_max <= 0) return 0;

        // Drain any prior async swaps / deferred unpins and ensure `stream` finished prefill compute
        // so `d_cold_scratch_` and `swaps_[0..kMaxInflightSwaps-1].ev_comp_done` are 100% idle.
        (void)flush_swaps();
        tier1.drain_all_deferred_unpins();
        if (gpu_allocated_ && stream != nullptr) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                (void)cudaGetLastError();
                return 0;
            }
        }

        const int L_end = (std::min)(layer_count, shape_.num_layers);
        const bool rr_pin_on = m5_round_robin_pin_enabled();
        const bool bidir_allowed = m5_2tier_zipf_enabled();
        const size_t slab_b = static_cast<size_t>(layout_.slab_bytes);
        const int stage_cap = (d_cold_scratch_ != nullptr && cold_scratch_slots_ > 0)
            ? cold_scratch_slots_
            : ((d_swap_stage_ != nullptr) ? kMaxBidirStages : 0);
        const int chunk_cap = gpu_allocated_
            ? (std::max)(1, (std::min)(kMaxInflightSwaps, (stage_cap > 0) ? stage_cap : kMaxInflightSwaps))
            : kMaxInflightSwaps;

        auto stage_ptr = [&](int idx) noexcept -> uint8_t* {
            if (d_cold_scratch_ != nullptr && idx < cold_scratch_slots_) {
                return cold_scratch_slot_ptr(idx);
            }
            return swap_stage_slot_ptr(idx);
        };

        std::vector<uint8_t> t1_avail(static_cast<size_t>(shape_.num_experts), 0u);
        int total_promoted = 0;

        for (int layer = 0; layer < L_end; ++layer) {
            const int act_slots = active_slots_per_layer_[static_cast<size_t>(layer)];
            if (act_slots <= 0 || act_slots >= shape_.num_experts) continue;

            const size_t lbase_exp  = static_cast<size_t>(layer) * static_cast<size_t>(shape_.num_experts);
            const size_t lbase_slot = static_cast<size_t>(layer) * static_cast<size_t>(slots_per_layer_);

            std::vector<uint8_t> slot_locked(static_cast<size_t>(act_slots), 0u);
            for (int s = 0; s < act_slots; ++s) {
                if (slot_state_[lbase_slot + static_cast<size_t>(s)] == SlotState::SWAPPING_IN ||
                    slot_state_[lbase_slot + static_cast<size_t>(s)] == SlotState::LENT_PREFILL) {
                    slot_locked[static_cast<size_t>(s)] = 1u;
                }
            }

            tier1.layer_availability_mask(layer, t1_avail.data());
            const auto proposals = tracker_.select_verify_swaps(
                layer,
                expert_to_slot_.data() + lbase_exp,
                slot_to_expert_.data() + lbase_slot,
                slot_locked.data(),
                act_slots,
                t1_avail.data(),
                eff_max,
                /*hysteresis_ratio=*/1.10f,
                /*min_promote_score=*/1.5f,
                /*min_residency_steps=*/0ULL);
            if (proposals.empty()) continue;

            struct BulkItem {
                SwapProposal prop;
                int          t1_slot     = -1;
                int          cur_victim  = -1;
                bool         need_bidir  = false;
                SlotState    prev_state  = SlotState::EMPTY;
            };

            std::vector<int32_t> excl_exps;
            if (rr_pin_on) {
                excl_exps.reserve(proposals.size());
                for (const auto& pp : proposals) excl_exps.push_back(pp.promote_id);
            }

            std::vector<BulkItem> items;
            items.reserve(proposals.size());
            for (const auto& p : proposals) {
                const size_t gslot = lbase_slot + static_cast<size_t>(p.vram_slot);
                const int cur_victim = slot_to_expert_[gslot];
                int t1_slot = tier1.find_slot(layer, p.promote_id);
                if (t1_slot < 0) continue;

                const bool victim_unmirrored = (cur_victim >= 0 && tier1.find_slot(layer, cur_victim) < 0);
                if (victim_unmirrored && !bidir_allowed) {
                    // Never drop an unmirrored VRAM expert when 2-tier lossless swap is disabled!
                    continue;
                }
                if (victim_unmirrored && gpu_allocated_ && stage_cap <= 0) {
                    continue;
                }

                // Lever #1a: Lazily migrate coldest pinned Tier-1 expert to pageable so evicted VRAM victim
                // lands in CUDA-pinned RAM and both H2D & D2H use pinned host memory!
                if (victim_unmirrored && rr_pin_on && !tier1.is_slot_cuda_pinned(t1_slot)) {
                    const int cold_p = tier1.find_coldest_pinned_slot(
                        layer, tracker_, p.evict_ema, excl_exps.data(), static_cast<int>(excl_exps.size()));
                    if (cold_p >= 0 && tier1.swap_slots_host(t1_slot, cold_p)) {
                        t1_slot = cold_p;
                        ++tier1_pin_migrations_;
                    }
                }

                items.push_back(BulkItem{p, t1_slot, cur_victim, victim_unmirrored, slot_state_[gslot]});
            }
            if (items.empty()) continue;

            // Execute in full-duplex pipelined chunks of `chunk_cap` (H2D on `stream` || D2H on `st_swap_`!)
            for (size_t beg = 0; beg < items.size(); beg += static_cast<size_t>(chunk_cap)) {
                const size_t end = (std::min)(items.size(), beg + static_cast<size_t>(chunk_cap));
                std::vector<BulkItem> active_chunk;
                active_chunk.reserve(end - beg);

                // Phase 1: Pin/detach Tier-1 slots & detach VRAM victims before any DMA
                for (size_t i = beg; i < end; ++i) {
                    BulkItem it = items[i];
                    if (it.need_bidir) {
                        if (!tier1.detach_slot_for_swap(it.t1_slot)) continue;
                    } else {
                        if (!tier1.pin_slot(it.t1_slot)) continue;
                    }
                    const size_t gslot = lbase_slot + static_cast<size_t>(it.prop.vram_slot);
                    if (it.cur_victim >= 0) {
                        expert_to_slot_[lbase_exp + static_cast<size_t>(it.cur_victim)] = -1;
                    }
                    slot_to_expert_[gslot] = -1;
                    slot_state_[gslot]     = SlotState::SWAPPING_IN;
                    active_chunk.push_back(it);
                }
                if (active_chunk.empty()) continue;

                bool dma_ok = true;
                if (gpu_allocated_) {
                    cudaStream_t h2d_st = (stream != nullptr) ? stream : st_swap_;
                    uint8_t* layer_vram = layer_pool_ptr(layer);

                    // Stage 1: Fast HBM D2D backup of all bidirectional VRAM victims into staging buffer (~2 us each)
                    for (size_t k = 0; k < active_chunk.size() && dma_ok; ++k) {
                        const auto& it = active_chunk[k];
                        if (!it.need_bidir) continue;
                        uint8_t* d_st  = stage_ptr(static_cast<int>(k));
                        uint8_t* d_src = layer_vram + static_cast<size_t>(it.prop.vram_slot) * slab_b;
                        if (d_st == nullptr ||
                            cudaMemcpyAsync(d_st, d_src, slab_b, cudaMemcpyDeviceToDevice, h2d_st) != cudaSuccess) {
                            dma_ok = false;
                        }
                    }

                    // Stage 2: Pipelined Full-Duplex H2D (h2d_st) || D2H (st_swap_)!
                    // Item `k` D2H writes RAM[t1_slot_k] ONLY AFTER item `k` H2D finishes reading RAM[t1_slot_k],
                    // overlapping cleanly with item `k+1`'s H2D on the opposite PCIe 5.0 duplex lane!
                    for (size_t k = 0; k < active_chunk.size() && dma_ok; ++k) {
                        const auto& it = active_chunk[k];
                        uint8_t* d_dst  = layer_vram + static_cast<size_t>(it.prop.vram_slot) * slab_b;
                        uint8_t* h_slab = tier1.slot_ptr(it.t1_slot);
                        if (h_slab == nullptr ||
                            cudaMemcpyAsync(d_dst, h_slab, slab_b, cudaMemcpyHostToDevice, h2d_st) != cudaSuccess) {
                            dma_ok = false;
                            break;
                        }
                        if (it.need_bidir) {
                            uint8_t* d_st = stage_ptr(static_cast<int>(k));
                            if (cudaEventRecord(swaps_[k].ev_comp_done, h2d_st) != cudaSuccess ||
                                cudaStreamWaitEvent(st_swap_, swaps_[k].ev_comp_done, 0) != cudaSuccess ||
                                cudaMemcpyAsync(h_slab, d_st, slab_b, cudaMemcpyDeviceToHost, st_swap_) != cudaSuccess) {
                                dma_ok = false;
                                break;
                            }
                        }
                    }

                    if (cudaStreamSynchronize(h2d_st) != cudaSuccess) dma_ok = false;
                    if (cudaStreamSynchronize(st_swap_) != cudaSuccess) dma_ok = false;
                }

                // Phase 3: Commit or cleanly abort every item in the chunk (0 leaked pins!)
                for (const auto& it : active_chunk) {
                    const size_t gslot = lbase_slot + static_cast<size_t>(it.prop.vram_slot);
                    if (dma_ok) {
                        slot_to_expert_[gslot] = it.prop.promote_id;
                        slot_state_[gslot]     = SlotState::RESIDENT;
                        expert_to_slot_[lbase_exp + static_cast<size_t>(it.prop.promote_id)] = it.prop.vram_slot;
                        if (it.need_bidir && it.cur_victim >= 0) {
                            (void)tier1.commit_reserved_slot(it.t1_slot, layer, it.cur_victim);
                            ++bidir_swaps_committed_;
                        }
                        tier1.unpin_slot(it.t1_slot);
                        tracker_.record_promoted(layer, it.prop.promote_id);
                        ++swaps_scheduled_;
                        ++swaps_committed_;
                        ++total_promoted;
                    } else {
                        (void)cudaGetLastError();
                        slot_state_[gslot]     = SlotState::EMPTY;
                        slot_to_expert_[gslot] = -1;
                        tier1.unpin_slot(it.t1_slot);
                    }
                }
                if (!dma_ok) return total_promoted;
            }
        }
        return total_promoted;
    }

    uint64_t swaps_scheduled() const noexcept { return swaps_scheduled_; }
    uint64_t swaps_committed() const noexcept { return swaps_committed_; }
    uint64_t bidir_swaps_committed() const noexcept { return bidir_swaps_committed_; }
    uint64_t tier1_pin_migrations() const noexcept { return tier1_pin_migrations_; }

    int inflight_swap_count() const noexcept {
        int c = 0;
        for (int i = 0; i < kMaxInflightSwaps; ++i) {
            if (swaps_[i].active) ++c;
        }
        return c;
    }

private:
    uint8_t* swap_stage_slot_ptr(int stage_idx) noexcept {
        if (!gpu_allocated_ || d_swap_stage_ == nullptr || stage_idx < 0 || stage_idx >= kMaxBidirStages) {
            return nullptr;
        }
        return static_cast<uint8_t*>(d_swap_stage_) +
               static_cast<size_t>(stage_idx) * static_cast<size_t>(layout_.slab_bytes);
    }

    static void release_swap_pin(PendingSwapRecord& rec) noexcept {
        if (rec.src_tier1 != nullptr && rec.src_tier1_slot >= 0) {
            rec.src_tier1->unpin_slot(rec.src_tier1_slot);
        }
        rec.src_tier1      = nullptr;
        rec.src_tier1_slot = -1;
    }

    void release_bidir_stage(PendingSwapRecord& rec) noexcept {
        if (rec.bidir_stage >= 0 && rec.bidir_stage < kMaxBidirStages) {
            bidir_stage_busy_[static_cast<size_t>(rec.bidir_stage)] = false;
        }
        rec.bidir_stage = -1;
    }

    void commit_record_unlocked(PendingSwapRecord& rec) noexcept {
        const size_t lbase_exp  = static_cast<size_t>(rec.layer) * static_cast<size_t>(shape_.num_experts);
        const size_t lbase_slot = static_cast<size_t>(rec.layer) * static_cast<size_t>(slots_per_layer_);
        const size_t gslot      = lbase_slot + static_cast<size_t>(rec.vram_slot);

        slot_to_expert_[gslot] = rec.promote_id;
        slot_state_[gslot]     = SlotState::RESIDENT;
        expert_to_slot_[lbase_exp + static_cast<size_t>(rec.promote_id)] = rec.vram_slot;
        if (rec.bidirectional && rec.src_tier1 != nullptr && rec.src_tier1_slot >= 0 && rec.evict_id >= 0) {
            (void)rec.src_tier1->commit_reserved_slot(rec.src_tier1_slot, rec.layer, rec.evict_id);
            ++bidir_swaps_committed_;
        }
        tracker_.record_promoted(rec.layer, rec.promote_id);
        release_swap_pin(rec);
        release_bidir_stage(rec);
        rec.bidirectional = false;
        rec.active        = false;
        ++swaps_committed_;
    }

    void abort_record_unlocked(PendingSwapRecord& rec) noexcept {
        const size_t gslot = static_cast<size_t>(rec.layer) * static_cast<size_t>(slots_per_layer_) +
                             static_cast<size_t>(rec.vram_slot);
        if (gslot < slot_state_.size()) {
            slot_state_[gslot]     = SlotState::EMPTY;
            slot_to_expert_[gslot] = -1;
        }
        release_swap_pin(rec);
        release_bidir_stage(rec);
        rec.bidirectional = false;
        rec.active        = false;
    }

    TieredMoeShape        shape_{};
    ExpertSlotLayout      layout_{};
    bool                  initialized_        = false;
    bool                  gpu_allocated_      = false;
    int                   slots_per_layer_    = 0;
    int                   cold_scratch_slots_ = 0;
    void*                 d_hot_pool_         = nullptr;
    void*                 d_cold_scratch_     = nullptr;
    void*                 d_swap_stage_       = nullptr;
    size_t                hot_pool_bytes_     = 0;
    size_t                cold_scratch_bytes_ = 0;
    size_t                swap_stage_bytes_   = 0;
    cudaStream_t          st_swap_            = nullptr;

    std::vector<int32_t>   expert_to_slot_;
    std::vector<int32_t>   slot_to_expert_;
    std::vector<SlotState> slot_state_;
    std::vector<int>       active_slots_per_layer_;
    ZipfExpertTracker      tracker_;

    std::array<PendingSwapRecord, kMaxInflightSwaps> swaps_{};
    std::array<bool, kMaxBidirStages>                bidir_stage_busy_{false, false};
    uint64_t swaps_scheduled_       = 0;
    uint64_t swaps_committed_       = 0;
    uint64_t bidir_swaps_committed_ = 0;
    uint64_t tier1_pin_migrations_  = 0;
};

// Free helper for Lever #2: Prefill-Tracked Zipf Bulk Promotion (`OPTC_M5_PREFILL_ZIPF=1`).
inline int promote_prefill_hot_experts(
    int layer_count,
    Tier0VramExpertPool& tier0,
    Tier1HostExpertStore& tier1,
    cudaStream_t stream,
    int max_swaps_per_layer = 32
) {
    return tier0.promote_prefill_hot_experts(layer_count, tier1, stream, max_swaps_per_layer);
}

// ============================================================================
// 8. High-Level 3-Tier Heterogeneous Dispatch Telemetry
// ============================================================================
struct TieredMoeStepStats {
    int    hot_count     = 0;
    int    cold_cpu      = 0;
    int    cold_pcie     = 0;
    int    nvme_faults   = 0;
    int    skipped_micro = 0;
    int    swaps_started = 0;
    int    swaps_done    = 0;
    double wall_ms       = 0.0;
    double cpu_cold_ms   = 0.0;
};

} // namespace optc::tiered_moe
