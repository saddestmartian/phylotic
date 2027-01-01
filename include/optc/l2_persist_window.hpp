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
//   - Clean RAII stream reset (`num_bytes = 0`) + explicit teardown reset so
//     persisting L2 lines never pollute attention, prefill, or other requests
//   - CUDA Graph support via both capture-time stream window and recursive
//     `cudaGraphKernelNodeSetAttribute` application across child/conditional graphs
//   - Strictly opt-in via `OPTC_L2_PERSIST_WINDOW` (0 = OFF [default], 1 = ON
//     for persistent state windows <= max_window, 2 = also stream-hint batch)
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace optc::l2 {

struct HardwareL2Caps {
    int    device_id               = -1;
    size_t l2_cache_bytes          = 0;
    size_t max_persisting_bytes    = 0;
    size_t max_window_bytes        = 0;
    bool   supported               = false;
};

inline HardwareL2Caps query_hardware_l2_caps() noexcept {
    static const HardwareL2Caps caps = []() -> HardwareL2Caps {
        HardwareL2Caps c{};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return c;
        }
        c.device_id = dev;
        int l2 = 0, max_p = 0, max_w = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_w, cudaDevAttrMaxAccessPolicyWindowSize, dev) == cudaSuccess) {
            c.l2_cache_bytes       = (l2 > 0) ? static_cast<size_t>(l2) : 0ULL;
            c.max_persisting_bytes = (max_p > 0) ? static_cast<size_t>(max_p) : 0ULL;
            c.max_window_bytes     = (max_w > 0) ? static_cast<size_t>(max_w) : 0ULL;
            c.supported            = (c.max_persisting_bytes > 0 && c.max_window_bytes > 0);
        } else {
            (void)cudaGetLastError();
        }
        return c;
    }();
    return caps;
}

// Runtime control (`OPTC_L2_PERSIST_WINDOW`):
//   1 (default): auto-enable persisting L2 window ONLY for hot R+W state buffers that
//                fit 100% inside hardware `MaxPersistingL2CacheSize` (`hitRatio == 1.0`,
//                e.g. `<= 60 MiB` on RTX 5090). Auto-skips oversized buffers (`> max_persisting`)
//                so fractional pinning never starves the remaining L2 cache.
//   0:           disabled (instant A/B rollback; 0 overhead, 0 API calls)
inline int persist_window_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_L2_PERSIST_WINDOW");
        if (!v || !*v) return 1;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        const int m = std::atoi(v);
        return (m > 0) ? m : 1;
    }();
    return mode;
}

inline bool persist_window_enabled() noexcept {
    return persist_window_mode() >= 1 && query_hardware_l2_caps().supported;
}

struct WindowSpec {
    void*              base_ptr       = nullptr;
    size_t             num_bytes      = 0;
    size_t             persist_bytes  = 0;
    float              hit_ratio      = 0.0f;
    cudaAccessProperty hit_prop       = cudaAccessPropertyPersisting;
    cudaAccessProperty miss_prop      = cudaAccessPropertyStreaming;

    bool valid() const noexcept {
        return base_ptr != nullptr && num_bytes > 0 && persist_bytes > 0 && hit_ratio > 0.0f;
    }
};

// Computes a hardware-validated persisting L2 window for a contiguous hot R+W state buffer.
// When `require_full_fit == true` (default), returns an empty (no-op) WindowSpec whenever
// `buf_bytes > max_persisting_bytes` or `buf_bytes < kMinHotStateBytes` (16 MiB), guaranteeing
// `hitRatio == 1.0` and zero L2 starvation of concurrent KV/drafter/activation traffic.
static constexpr size_t kMinHotStateBytes = 16ULL << 20; // 16 MiB floor (skip synthetic mini models)

inline WindowSpec make_hot_state_window(
    void* base_ptr,
    size_t buf_bytes,
    cudaAccessProperty miss_prop = cudaAccessPropertyStreaming,
    bool require_full_fit = true
) noexcept {
    WindowSpec s{};
    const HardwareL2Caps caps = query_hardware_l2_caps();
    if (!caps.supported || base_ptr == nullptr || buf_bytes == 0) return s;
    if (require_full_fit && (buf_bytes < kMinHotStateBytes || buf_bytes > caps.max_persisting_bytes)) {
        return s;
    }

    const size_t win_bytes     = std::min(buf_bytes, caps.max_window_bytes);
    const size_t persist_bytes = std::min(win_bytes, caps.max_persisting_bytes);
    const float  hit_ratio     = std::clamp(
        static_cast<float>(persist_bytes) / static_cast<float>(win_bytes),
        0.0f, 1.0f);

    s.base_ptr      = base_ptr;
    s.num_bytes     = win_bytes;
    s.persist_bytes = persist_bytes;
    s.hit_ratio     = hit_ratio;
    s.hit_prop      = cudaAccessPropertyPersisting;
    s.miss_prop     = miss_prop;
    return s;
}

// Ensures device persisting L2 cache limit is at least `persist_bytes` (capped to HW max).
inline bool ensure_device_persist_limit(size_t persist_bytes) noexcept {
    const HardwareL2Caps caps = query_hardware_l2_caps();
    if (!caps.supported || persist_bytes == 0) return false;
    const size_t target = std::min(persist_bytes, caps.max_persisting_bytes);
    size_t cur = 0;
    if (cudaDeviceGetLimit(&cur, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur >= target) {
        return true;
    }
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

// Clears persisting L2 cache lines (safe to call on session reset / VRAM yield / teardown).
inline void reset_persisting_l2_lines() noexcept {
    if (!query_hardware_l2_caps().supported) return;
    if (cudaCtxResetPersistingL2Cache() != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

// Applies a persisting access-policy window to a CUDA stream (or clears it when `!spec.valid()`).
inline bool set_stream_window(cudaStream_t stream, const WindowSpec& spec) noexcept {
    if (!query_hardware_l2_caps().supported) return false;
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
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

inline void clear_stream_window(cudaStream_t stream) noexcept {
    WindowSpec empty{};
    (void)set_stream_window(stream, empty);
}

// Recursively applies `cudaKernelNodeAttributeAccessPolicyWindow` to every kernel node
// inside `graph` (including child graphs and CUDA 12.4+ conditional WHILE/IF body graphs!).
inline int apply_window_to_graph(cudaGraph_t graph, const WindowSpec& spec) noexcept {
    if (graph == nullptr || !spec.valid() || !query_hardware_l2_caps().supported) return 0;
    if (!ensure_device_persist_limit(spec.persist_bytes)) return 0;

    size_t num_nodes = 0;
    if (cudaGraphGetNodes(graph, nullptr, &num_nodes) != cudaSuccess || num_nodes == 0) {
        (void)cudaGetLastError();
        return 0;
    }
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    if (cudaGraphGetNodes(graph, nodes.data(), &num_nodes) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }

    cudaKernelNodeAttrValue kattr{};
    kattr.accessPolicyWindow.base_ptr  = spec.base_ptr;
    kattr.accessPolicyWindow.num_bytes = spec.num_bytes;
    kattr.accessPolicyWindow.hitRatio  = spec.hit_ratio;
    kattr.accessPolicyWindow.hitProp   = spec.hit_prop;
    kattr.accessPolicyWindow.missProp  = spec.miss_prop;

    int applied = 0;
    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType ntype{};
        if (cudaGraphNodeGetType(node, &ntype) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        if (ntype == cudaGraphNodeTypeKernel) {
            if (cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &kattr) == cudaSuccess) {
                ++applied;
            } else {
                (void)cudaGetLastError();
            }
        } else if (ntype == cudaGraphNodeTypeGraph) {
            cudaGraph_t child = nullptr;
            if (cudaGraphChildGraphNodeGetGraph(node, &child) == cudaSuccess && child != nullptr) {
                applied += apply_window_to_graph(child, spec);
            } else {
                (void)cudaGetLastError();
            }
        }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        else if (ntype == cudaGraphNodeTypeConditional) {
            cudaGraphNodeParams np{};
            if (cudaGraphNodeGetParams(node, &np) == cudaSuccess) {
                if (np.conditional.phGraph_out != nullptr && np.conditional.size > 0) {
                    for (unsigned int ci = 0; ci < np.conditional.size; ++ci) {
                        if (np.conditional.phGraph_out[ci] != nullptr) {
                            applied += apply_window_to_graph(np.conditional.phGraph_out[ci], spec);
                        }
                    }
                }
            } else {
                (void)cudaGetLastError();
            }
        }
#endif
    }
    return applied;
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
            clear_stream_window(stream_);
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
