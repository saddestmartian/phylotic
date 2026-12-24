#pragma once
// ============================================================================
// Track B Rank 6 (B6): CUDA 13.x Green-Context SM-Partitioned Shadow-Drafting
//   Dynamically resolves CUDA Driver API Green Context entry points from
//   `nvcuda.dll` (Windows) / `libcuda.so.1` (Linux) with ZERO static `cuda.lib`
//   imports (preserving clean `WS2_32.dll` + `KERNEL32.dll` dependency gate!).
//
//   Partitions RTX 5090 SMs (170 SMs on Blackwell sm_120a) into:
//     - Shadow Green Context  (~24-32 SMs, default request 26 SMs) for drafter
//       shadow execution (e.g. DMTP / Hydra-EAGLE / EAGLE-3).
//     - Primary Green Context (remaining ~138-146 SMs) for target model work.
//   Gracefully falls back to standard non-blocking CUDA streams on older drivers.
// ============================================================================

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace optc {
namespace green_ctx {

inline bool green_ctx_shadow_enabled() noexcept {
    static bool en = [] {
        const char* e = std::getenv("OPTC_GREEN_CTX_SHADOW");
        if (e == nullptr || e[0] == '\0') return false;
        return !(e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N');
    }();
    return en;
}

inline int green_ctx_shadow_sms_requested() noexcept {
    const char* e = std::getenv("OPTC_GREEN_CTX_SHADOW_SMS");
    if (e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= 2 && v <= 128) return v;
    }
    return 26;
}

struct DriverGreenCtxApi {
    using PfnCuInit                  = CUresult(CUDAAPI*)(unsigned int);
    using PfnCuDeviceGet             = CUresult(CUDAAPI*)(CUdevice*, int);
    using PfnCuDeviceGetDevResource  = CUresult(CUDAAPI*)(CUdevice, CUdevResource*, CUdevResourceType);
    using PfnCuDevSmResourceSplit    = CUresult(CUDAAPI*)(CUdevResource*, unsigned int*, const CUdevResource*, CUdevResource*, unsigned int, unsigned int);
    using PfnCuDevResourceGenDesc    = CUresult(CUDAAPI*)(CUdevResourceDesc*, CUdevResource*, unsigned int);
    using PfnCuGreenCtxCreate        = CUresult(CUDAAPI*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
    using PfnCuGreenCtxDestroy       = CUresult(CUDAAPI*)(CUgreenCtx);
    using PfnCuGreenCtxStreamCreate  = CUresult(CUDAAPI*)(CUstream*, CUgreenCtx, unsigned int, int);
    using PfnCuGreenCtxGetDevRes     = CUresult(CUDAAPI*)(CUgreenCtx, CUdevResource*, CUdevResourceType);
    using PfnCuStreamDestroy         = CUresult(CUDAAPI*)(CUstream);

    PfnCuInit                 cuInitFn                 = nullptr;
    PfnCuDeviceGet            cuDeviceGetFn            = nullptr;
    PfnCuDeviceGetDevResource cuDeviceGetDevResourceFn = nullptr;
    PfnCuDevSmResourceSplit   cuDevSmResourceSplitFn   = nullptr;
    PfnCuDevResourceGenDesc   cuDevResourceGenDescFn   = nullptr;
    PfnCuGreenCtxCreate       cuGreenCtxCreateFn       = nullptr;
    PfnCuGreenCtxDestroy      cuGreenCtxDestroyFn      = nullptr;
    PfnCuGreenCtxStreamCreate cuGreenCtxStreamCreateFn = nullptr;
    PfnCuGreenCtxGetDevRes    cuGreenCtxGetDevResFn    = nullptr;
    PfnCuStreamDestroy        cuStreamDestroyFn        = nullptr;

    bool loaded = false;

    static const DriverGreenCtxApi& instance() {
        static DriverGreenCtxApi api = load_once();
        return api;
    }

private:
    static DriverGreenCtxApi load_once() {
        DriverGreenCtxApi api;
#ifdef _WIN32
        HMODULE mod = GetModuleHandleA("nvcuda.dll");
        if (!mod) mod = LoadLibraryA("nvcuda.dll");
        if (!mod) return api;
        auto sym = [mod](const char* name) -> void* {
            return reinterpret_cast<void*>(GetProcAddress(mod, name));
        };
#else
        void* mod = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!mod) return api;
        auto sym = [mod](const char* name) -> void* {
            return dlsym(mod, name);
        };
#endif
        api.cuInitFn                 = reinterpret_cast<PfnCuInit>(sym("cuInit"));
        api.cuDeviceGetFn            = reinterpret_cast<PfnCuDeviceGet>(sym("cuDeviceGet"));
        api.cuDeviceGetDevResourceFn = reinterpret_cast<PfnCuDeviceGetDevResource>(sym("cuDeviceGetDevResource"));
        api.cuDevSmResourceSplitFn   = reinterpret_cast<PfnCuDevSmResourceSplit>(sym("cuDevSmResourceSplitByCount"));
        api.cuDevResourceGenDescFn   = reinterpret_cast<PfnCuDevResourceGenDesc>(sym("cuDevResourceGenerateDesc"));
        api.cuGreenCtxCreateFn       = reinterpret_cast<PfnCuGreenCtxCreate>(sym("cuGreenCtxCreate"));
        api.cuGreenCtxDestroyFn      = reinterpret_cast<PfnCuGreenCtxDestroy>(sym("cuGreenCtxDestroy"));
        api.cuGreenCtxStreamCreateFn = reinterpret_cast<PfnCuGreenCtxStreamCreate>(sym("cuGreenCtxStreamCreate"));
        api.cuGreenCtxGetDevResFn    = reinterpret_cast<PfnCuGreenCtxGetDevRes>(sym("cuGreenCtxGetDevResource"));
        api.cuStreamDestroyFn        = reinterpret_cast<PfnCuStreamDestroy>(sym("cuStreamDestroy_v2"));
        if (!api.cuStreamDestroyFn) {
            api.cuStreamDestroyFn    = reinterpret_cast<PfnCuStreamDestroy>(sym("cuStreamDestroy"));
        }
        api.loaded = api.cuInitFn && api.cuDeviceGetFn && api.cuDeviceGetDevResourceFn &&
                     api.cuDevSmResourceSplitFn && api.cuDevResourceGenDescFn &&
                     api.cuGreenCtxCreateFn && api.cuGreenCtxDestroyFn &&
                     api.cuGreenCtxStreamCreateFn && api.cuGreenCtxGetDevResFn &&
                     api.cuStreamDestroyFn;
        return api;
    }
};

class GreenCtxShadowPartition {
public:
    GreenCtxShadowPartition() = default;
    ~GreenCtxShadowPartition() { destroy(); }
    GreenCtxShadowPartition(const GreenCtxShadowPartition&) = delete;
    GreenCtxShadowPartition& operator=(const GreenCtxShadowPartition&) = delete;

    // Partition device `dev_ordinal` into `shadow` (~want_shadow_sms SMs) + `primary` (remaining SMs).
    // Returns true if hardware Green Context SM partitioning succeeded; false if fell back to normal streams.
    bool init(int dev_ordinal = 0, unsigned int want_shadow_sms = 26, bool ignore_coschedule = false) {
        destroy();
        // Ensure CUDA runtime primary context is active on this device first (per CUDA docs).
        cudaError_t rt_err = cudaSetDevice(dev_ordinal);
        if (rt_err != cudaSuccess) {
            last_status_ = "cudaSetDevice_failed";
            return false;
        }
        rt_err = cudaFree(nullptr);
        if (rt_err != cudaSuccess) {
            last_status_ = "cudaFree_init_failed";
            return false;
        }

        const auto& api = DriverGreenCtxApi::instance();
        if (!api.loaded) {
            last_status_ = "driver_api_unavailable";
            return init_fallback_streams_();
        }
        if (api.cuInitFn(0) != CUDA_SUCCESS) {
            last_status_ = "cuInit_failed";
            return init_fallback_streams_();
        }
        CUdevice cu_dev = 0;
        if (api.cuDeviceGetFn(&cu_dev, dev_ordinal) != CUDA_SUCCESS) {
            last_status_ = "cuDeviceGet_failed";
            return init_fallback_streams_();
        }

        CUdevResource dev_sm{};
        if (api.cuDeviceGetDevResourceFn(cu_dev, &dev_sm, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS ||
            dev_sm.type != CU_DEV_RESOURCE_TYPE_SM) {
            last_status_ = "cuDeviceGetDevResource_failed";
            return init_fallback_streams_();
        }
        total_sms_       = dev_sm.sm.smCount;
        min_part_sms_    = dev_sm.sm.minSmPartitionSize;
        cosched_align_   = dev_sm.sm.smCoscheduledAlignment;

        if (total_sms_ <= min_part_sms_ * 2) {
            last_status_ = "insufficient_sms";
            return init_fallback_streams_();
        }

        const unsigned int split_flags = ignore_coschedule
            ? static_cast<unsigned int>(CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING)
            : 0u;
        unsigned int req_shadow = want_shadow_sms;
        if (req_shadow < min_part_sms_) req_shadow = min_part_sms_;
        if (req_shadow >= total_sms_ - min_part_sms_) req_shadow = min_part_sms_;

        CUdevResource shadow_res{};
        CUdevResource rem_res{};
        unsigned int nb_groups = 1;
        CUresult r = api.cuDevSmResourceSplitFn(&shadow_res, &nb_groups, &dev_sm, &rem_res, split_flags, req_shadow);
        if (r != CUDA_SUCCESS || nb_groups < 1 || rem_res.type != CU_DEV_RESOURCE_TYPE_SM || rem_res.sm.smCount == 0) {
            // Retry with ignore_coscheduling flag if strict alignment split failed
            nb_groups = 1;
            r = api.cuDevSmResourceSplitFn(
                &shadow_res, &nb_groups, &dev_sm, &rem_res,
                CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING, req_shadow);
            if (r != CUDA_SUCCESS || nb_groups < 1 || rem_res.type != CU_DEV_RESOURCE_TYPE_SM || rem_res.sm.smCount == 0) {
                last_status_ = "cuDevSmResourceSplitByCount_failed";
                return init_fallback_streams_();
            }
        }

        CUdevResourceDesc shadow_desc = nullptr;
        CUdevResourceDesc primary_desc = nullptr;
        if (api.cuDevResourceGenDescFn(&shadow_desc, &shadow_res, 1) != CUDA_SUCCESS ||
            api.cuDevResourceGenDescFn(&primary_desc, &rem_res, 1) != CUDA_SUCCESS) {
            last_status_ = "cuDevResourceGenerateDesc_failed";
            return init_fallback_streams_();
        }

        if (api.cuGreenCtxCreateFn(&shadow_ctx_, shadow_desc, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
            last_status_ = "cuGreenCtxCreate_shadow_failed";
            destroy();
            return init_fallback_streams_();
        }
        if (api.cuGreenCtxCreateFn(&primary_ctx_, primary_desc, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
            last_status_ = "cuGreenCtxCreate_primary_failed";
            destroy();
            return init_fallback_streams_();
        }

        // Verify actual assigned SM counts from both green contexts
        CUdevResource q_sh{}, q_pr{};
        if (api.cuGreenCtxGetDevResFn(shadow_ctx_, &q_sh, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
            shadow_sms_ = q_sh.sm.smCount;
        } else {
            shadow_sms_ = shadow_res.sm.smCount;
        }
        if (api.cuGreenCtxGetDevResFn(primary_ctx_, &q_pr, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
            primary_sms_ = q_pr.sm.smCount;
        } else {
            primary_sms_ = rem_res.sm.smCount;
        }

        if (api.cuGreenCtxStreamCreateFn(&shadow_cu_stream_, shadow_ctx_, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
            last_status_ = "cuGreenCtxStreamCreate_shadow_failed";
            destroy();
            return init_fallback_streams_();
        }
        streams_are_green_ = true;
        if (api.cuGreenCtxStreamCreateFn(&primary_cu_stream_, primary_ctx_, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
            last_status_ = "cuGreenCtxStreamCreate_primary_failed";
            destroy();
            return init_fallback_streams_();
        }

        green_active_ = true;
        last_status_  = "ok";
        return true;
    }

    void destroy() noexcept {
        const auto& api = DriverGreenCtxApi::instance();
        if (streams_are_green_) {
            if (shadow_cu_stream_ && api.cuStreamDestroyFn)  api.cuStreamDestroyFn(shadow_cu_stream_);
            if (primary_cu_stream_ && api.cuStreamDestroyFn) api.cuStreamDestroyFn(primary_cu_stream_);
        } else {
            if (shadow_cu_stream_)  cudaStreamDestroy(reinterpret_cast<cudaStream_t>(shadow_cu_stream_));
            if (primary_cu_stream_) cudaStreamDestroy(reinterpret_cast<cudaStream_t>(primary_cu_stream_));
        }
        if (shadow_ctx_ && api.cuGreenCtxDestroyFn)  api.cuGreenCtxDestroyFn(shadow_ctx_);
        if (primary_ctx_ && api.cuGreenCtxDestroyFn) api.cuGreenCtxDestroyFn(primary_ctx_);
        shadow_cu_stream_  = nullptr;
        primary_cu_stream_ = nullptr;
        shadow_ctx_        = nullptr;
        primary_ctx_       = nullptr;
        total_sms_         = 0;
        primary_sms_       = 0;
        shadow_sms_        = 0;
        min_part_sms_      = 0;
        cosched_align_     = 0;
        streams_are_green_ = false;
        green_active_      = false;
    }

    bool         is_green_active()       const noexcept { return green_active_; }
    cudaStream_t primary_stream()        const noexcept { return reinterpret_cast<cudaStream_t>(primary_cu_stream_); }
    cudaStream_t shadow_stream()         const noexcept { return reinterpret_cast<cudaStream_t>(shadow_cu_stream_); }
    unsigned int total_sms()             const noexcept { return total_sms_; }
    unsigned int primary_sms()           const noexcept { return primary_sms_; }
    unsigned int shadow_sms()            const noexcept { return shadow_sms_; }
    unsigned int min_partition_sms()     const noexcept { return min_part_sms_; }
    unsigned int coscheduled_alignment() const noexcept { return cosched_align_; }
    const std::string& last_status()     const noexcept { return last_status_; }

private:
    bool init_fallback_streams_() noexcept {
        cudaStream_t ps = nullptr, ss = nullptr;
        if (cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking) != cudaSuccess) {
            last_status_ += ":fallback_stream_failed";
            return false;
        }
        if (cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking) != cudaSuccess) {
            cudaStreamDestroy(ps);
            last_status_ += ":fallback_stream_failed";
            return false;
        }
        primary_cu_stream_ = reinterpret_cast<CUstream>(ps);
        shadow_cu_stream_  = reinterpret_cast<CUstream>(ss);
        streams_are_green_ = false;
        green_active_      = false;
        return false;
    }

    CUgreenCtx   shadow_ctx_        = nullptr;
    CUgreenCtx   primary_ctx_       = nullptr;
    CUstream     shadow_cu_stream_  = nullptr;
    CUstream     primary_cu_stream_ = nullptr;
    unsigned int total_sms_         = 0;
    unsigned int primary_sms_       = 0;
    unsigned int shadow_sms_        = 0;
    unsigned int min_part_sms_      = 0;
    unsigned int cosched_align_     = 0;
    bool         streams_are_green_ = false;
    bool         green_active_      = false;
    std::string  last_status_;
};

} // namespace green_ctx
} // namespace optc
