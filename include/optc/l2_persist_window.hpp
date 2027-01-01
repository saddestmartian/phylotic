#pragma once
// ============================================================================
// Persistent L2 Access-Policy Window Manager (`include/optc/l2_persist_window.hpp`)
//
// Hardware-pinned L2 cache residency (`cudaLimitPersistingL2CacheSize` +
// `cudaAccessPolicyWindow`) for hot read-write recurrent/SWA states (e.g.,
// GDN `S_t`, GDP `S_t`, SWA KV rings) under heavy streaming MoE/dense weight
// traffic on Blackwell (`sm_120a`) and Ampere+ GPUs.
//
// Guarantees:
//   - 100% bit-exact (`TVD=0`, zero weight repack, zero kernel register tax)
//   - Strict full-fit auto-gating (`16 MiB <= buf_bytes <= MaxPersistingL2CacheSize`,
//     `buf_bytes <= MaxAccessPolicyWindowSize`, 128 B alignment) so fractional
//     pinning never starves concurrent KV/drafter/activation traffic
//   - Clean RAII stream reset (`num_bytes = 0`) + mutex-guarded symmetric
//     `reset_persisting_l2_and_limit()` on teardown / session reset / VRAM yield
//   - Runtime control via `OPTC_L2_PERSIST_WINDOW` (`1` = ON [default, auto-gated],
//     `0` / `off` / `false` / `no` = OFF; unrecognized values fail closed to `0`)
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>

namespace optc::l2 {

struct HardwareL2Caps {
    int    device_id            = -1;
    size_t l2_cache_bytes       = 0;
    size_t max_persisting_bytes = 0;
    size_t max_window_bytes     = 0;
    bool   supported            = false;
};

namespace detail {

static constexpr int kMaxCachedDevices = 16;

inline std::mutex& persist_l2_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

struct DeviceCapsCache {
    std::array<HardwareL2Caps, kMaxCachedDevices> caps{};
    std::array<bool, kMaxCachedDevices>           valid{};
};

inline DeviceCapsCache& device_caps_cache() noexcept {
    static DeviceCapsCache cache;
    return cache;
}

inline HardwareL2Caps probe_device_l2_caps_uncached(int dev, bool& ok_out) noexcept {
    HardwareL2Caps c{};
    c.device_id = dev;
    ok_out = false;
    int l2 = 0, max_p = 0, max_w = 0;
    const cudaError_t e1 = cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
    const cudaError_t e2 = cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, dev);
    const cudaError_t e3 = cudaDeviceGetAttribute(&max_w, cudaDevAttrMaxAccessPolicyWindowSize, dev);
    if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess) {
        c.l2_cache_bytes       = (l2 > 0) ? static_cast<size_t>(l2) : 0ULL;
        c.max_persisting_bytes = (max_p > 0) ? static_cast<size_t>(max_p) : 0ULL;
        c.max_window_bytes     = (max_w > 0) ? static_cast<size_t>(max_w) : 0ULL;
        c.supported            = (c.max_persisting_bytes > 0 && c.max_window_bytes > 0);
        ok_out                 = true;
    } else {
        (void)cudaGetLastError();
    }
    return c;
}

inline bool stream_is_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamGetCaptureInfo(stream, &status, nullptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return true; // Fail closed: avoid mutating stream attributes on capture-info error.
    }
    return status != cudaStreamCaptureStatusNone;
}

} // namespace detail

// Per-device hardware L2 capability query (cached per active device_id only on cudaSuccess).
inline HardwareL2Caps query_hardware_l2_caps() noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return HardwareL2Caps{};
    }
    if (dev < detail::kMaxCachedDevices) {
        std::lock_guard<std::mutex> lk(detail::persist_l2_mutex());
        auto& cache = detail::device_caps_cache();
        if (cache.valid[static_cast<size_t>(dev)]) {
            return cache.caps[static_cast<size_t>(dev)];
        }
        bool ok = false;
        const HardwareL2Caps probed = detail::probe_device_l2_caps_uncached(dev, ok);
        if (ok) {
            cache.caps[static_cast<size_t>(dev)]  = probed;
            cache.valid[static_cast<size_t>(dev)] = true;
        }
        return probed;
    }
    bool ok = false;
    return detail::probe_device_l2_caps_uncached(dev, ok);
}

// Strict whitespace-trimmed, case-insensitive boolean env parser (fails closed to 0 on unknown).
//   nullptr / empty / whitespace-only -> 1 (default ON, full-fit auto-gated)
//   "1" / "true" / "on" / "yes"       -> 1
//   "0" / "false" / "off" / "no"      -> 0
//   anything else (e.g. "-1", "foo")  -> 0 (fail closed)
inline int parse_persist_window_env(const char* raw) noexcept {
    if (raw == nullptr) return 1;
    const char* beg = raw;
    while (*beg == ' ' || *beg == '\t' || *beg == '\r' || *beg == '\n') ++beg;
    if (*beg == '\0') return 1;
    const char* end = beg;
    while (*end != '\0') ++end;
    while (end > beg && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;

    std::string norm;
    norm.reserve(static_cast<size_t>(end - beg));
    for (const char* p = beg; p < end; ++p) {
        norm.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    if (norm == "1" || norm == "true" || norm == "on" || norm == "yes") return 1;
    if (norm == "0" || norm == "false" || norm == "off" || norm == "no") return 0;
    return 0;
}

// Runtime control (`OPTC_L2_PERSIST_WINDOW`):
//   1 (default): auto-enable persisting L2 window ONLY for hot R+W state buffers that
//                fit 100% inside hardware `MaxPersistingL2CacheSize` (`hitRatio == 1.0`,
//                e.g. `<= 60 MiB` on RTX 5090). Auto-skips oversized buffers (`> max_persisting`)
//                so fractional pinning never starves the remaining L2 cache.
//   0:           disabled (instant A/B rollback; 0 overhead, 0 API calls)
inline int persist_window_mode() noexcept {
    static const int mode = parse_persist_window_env(std::getenv("OPTC_L2_PERSIST_WINDOW"));
    return mode;
}

inline bool persist_window_enabled() noexcept {
    return persist_window_mode() >= 1 && query_hardware_l2_caps().supported;
}

struct WindowSpec {
    void*              base_ptr      = nullptr;
    size_t             num_bytes     = 0;
    size_t             persist_bytes = 0;
    float              hit_ratio     = 0.0f;
    cudaAccessProperty hit_prop      = cudaAccessPropertyPersisting;
    cudaAccessProperty miss_prop     = cudaAccessPropertyStreaming;

    bool valid() const noexcept {
        return base_ptr != nullptr && num_bytes > 0 && persist_bytes > 0 && hit_ratio > 0.0f;
    }
};

static constexpr size_t kMinHotStateBytes = 16ULL << 20; // 16 MiB floor (skip synthetic mini models)
static constexpr size_t kWindowPtrAlign   = 128ULL;      // 128 B cache-line alignment invariant

// Pure hardware-caps window builder (testable directly with synthetic HardwareL2Caps!).
// When `require_full_fit == true` (default), returns an empty (no-op) WindowSpec whenever
// `buf_bytes < kMinHotStateBytes`, `buf_bytes > caps.max_persisting_bytes`,
// `buf_bytes > caps.max_window_bytes`, or `base_ptr` is not 128 B aligned.
inline WindowSpec make_hot_state_window_for_caps(
    const HardwareL2Caps& caps,
    void* base_ptr,
    size_t buf_bytes,
    cudaAccessProperty miss_prop = cudaAccessPropertyStreaming,
    bool require_full_fit = true
) noexcept {
    WindowSpec s{};
    if (!caps.supported || base_ptr == nullptr || buf_bytes == 0) return s;
    if ((reinterpret_cast<uintptr_t>(base_ptr) & (kWindowPtrAlign - 1ULL)) != 0ULL) return s;
    if (require_full_fit &&
        (buf_bytes < kMinHotStateBytes ||
         buf_bytes > caps.max_persisting_bytes ||
         buf_bytes > caps.max_window_bytes)) {
        return s;
    }

    const size_t win_bytes     = std::min(buf_bytes, caps.max_window_bytes);
    const size_t persist_bytes = std::min(win_bytes, caps.max_persisting_bytes);
    if (win_bytes == 0 || persist_bytes == 0) return s;
    const double ratio_d = (win_bytes <= persist_bytes)
        ? 1.0
        : std::clamp(static_cast<double>(persist_bytes) / static_cast<double>(win_bytes), 0.0, 1.0);

    s.base_ptr      = base_ptr;
    s.num_bytes     = win_bytes;
    s.persist_bytes = persist_bytes;
    s.hit_ratio     = static_cast<float>(ratio_d);
    s.hit_prop      = cudaAccessPropertyPersisting;
    s.miss_prop     = miss_prop;
    return s;
}

inline WindowSpec make_hot_state_window(
    void* base_ptr,
    size_t buf_bytes,
    cudaAccessProperty miss_prop = cudaAccessPropertyStreaming,
    bool require_full_fit = true
) noexcept {
    return make_hot_state_window_for_caps(
        query_hardware_l2_caps(), base_ptr, buf_bytes, miss_prop, require_full_fit);
}

// Mutex-guarded device persisting L2 limit raise (eliminates TOCTOU race across threads).
inline bool ensure_device_persist_limit(size_t persist_bytes) noexcept {
    const HardwareL2Caps caps = query_hardware_l2_caps();
    if (!caps.supported || persist_bytes == 0) return false;
    const size_t target = std::min(persist_bytes, caps.max_persisting_bytes);

    std::lock_guard<std::mutex> lk(detail::persist_l2_mutex());
    size_t cur = 0;
    const cudaError_t get_err = cudaDeviceGetLimit(&cur, cudaLimitPersistingL2CacheSize);
    if (get_err == cudaSuccess && cur >= target) {
        return true;
    }
    if (get_err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    const cudaError_t set_err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target);
    if (set_err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

// Clears persisting L2 cache lines only (leaves device limit intact).
inline void reset_persisting_l2_lines() noexcept {
    if (!query_hardware_l2_caps().supported) return;
    std::lock_guard<std::mutex> lk(detail::persist_l2_mutex());
    const cudaError_t err = cudaCtxResetPersistingL2Cache();
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

// Symmetric teardown helper: resets persisting L2 lines AND restores device
// `cudaLimitPersistingL2CacheSize` back to `0` so idle/destroyed runners never leak
// L2 set-aside quota into co-tenant processes or subsequent workloads.
inline void reset_persisting_l2_and_limit() noexcept {
    if (!query_hardware_l2_caps().supported) return;
    std::lock_guard<std::mutex> lk(detail::persist_l2_mutex());
    const cudaError_t e_rst = cudaCtxResetPersistingL2Cache();
    if (e_rst != cudaSuccess) {
        (void)cudaGetLastError();
    }
    const cudaError_t e_lim = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0ULL);
    if (e_lim != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

// Applies a persisting access-policy window to a CUDA stream (or clears it when `!spec.valid()`).
// Refuses cleanly if the stream is currently mid-CUDA-Graph capture.
inline bool set_stream_window(cudaStream_t stream, const WindowSpec& spec) noexcept {
    if (!query_hardware_l2_caps().supported) return false;
    if (detail::stream_is_capturing(stream)) return false;

    cudaStreamAttrValue attr{};
    if (spec.valid()) {
        if (!ensure_device_persist_limit(spec.persist_bytes)) return false;
        attr.accessPolicyWindow.base_ptr  = spec.base_ptr;
        attr.accessPolicyWindow.num_bytes = spec.num_bytes;
        attr.accessPolicyWindow.hitRatio  = spec.hit_ratio;
        attr.accessPolicyWindow.hitProp   = spec.hit_prop;
        attr.accessPolicyWindow.missProp  = spec.miss_prop;
    } else {
        attr.accessPolicyWindow.base_ptr  = nullptr;
        attr.accessPolicyWindow.num_bytes = 0;
        attr.accessPolicyWindow.hitRatio  = 0.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
    }
    const cudaError_t err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

inline void clear_stream_window(cudaStream_t stream) noexcept {
    WindowSpec empty{};
    (void)set_stream_window(stream, empty);
}

// RAII Stream Access-Policy Window Guard (automatic zero-pollution reset on scope exit!)
class ScopedL2PersistWindow {
public:
    ScopedL2PersistWindow() = default;

    ScopedL2PersistWindow(cudaStream_t stream, const WindowSpec& spec, bool enabled = true) noexcept {
        activate(stream, spec, enabled);
    }

    ~ScopedL2PersistWindow() {
        reset();
    }

    void activate(cudaStream_t stream, const WindowSpec& spec, bool enabled = true) noexcept {
        reset();
        if (!enabled || !spec.valid()) return;
        if (set_stream_window(stream, spec)) {
            stream_ = stream;
            active_ = true;
        }
    }

    void reset() noexcept {
        if (active_) {
            const cudaStream_t st = stream_;
            clear_stream_window(st);
            if (!detail::stream_is_capturing(st)) {
                // Release the device persisting L2 set-aside immediately on solo decode exit so
                // subsequent compute-bound prefill and batched GEMMs recover the full L2 capacity.
                reset_persisting_l2_and_limit();
            }
            active_ = false;
            stream_ = nullptr;
        }
    }

    bool active() const noexcept { return active_; }

    ScopedL2PersistWindow(const ScopedL2PersistWindow&) = delete;
    ScopedL2PersistWindow& operator=(const ScopedL2PersistWindow&) = delete;

private:
    cudaStream_t stream_ = nullptr;
    bool         active_ = false;
};

} // namespace optc::l2
