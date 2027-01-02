#pragma once
// High-Throughput T=1 CPU-AVX2+FMA EXL3_MCG (`0xCBAC1FED`, `bits_x2=4`, 2.0 bpw) Cold-Expert Executor
// (`include/optc/exl3_mcg_cpu_exec.hpp`)
//
// Designed for Lever #4 simultaneous heterogeneous decode on high-bandwidth DDR5 workstations
// (e.g. Intel Core i9-14900K + RTX 5090):
//   - Persistent low-latency worker pool (default `min(16, hw_threads)` threads, override via
//     `OPTC_EXL3_CPU_THREADS`) with lock-free spin-before-park atomic generation wake and
//     preemption-safe yield backoff (zero per-layer std::thread creation, clean destructor shutdown).
//   - Exact `EXL3_MCG` (`0xCBAC1FED`) `bits_x2 = 4` (2.0 bpw) `had_128` + `suh`/`svh` SwiGLU (and
//     optional Clamped-ReLU^2) T=1 expert GEMV for any `H % 128 == 0`, `I % 128 == 0`.
//   - Key Microarchitectural Insight (zero-spill AVX2+FMA+F16C `AVX2_F16C_NOSPILL` default &
//     `AVX2_BITF32_NOSPILL` F16C-free fallback):
//       Every `mcg` (`(state * 0xCBAC1FED & 0x8fff8fff) ^ 0x3b603b60`) half-precision summand is a
//       STRICTLY NORMALIZED FP16 value with biased exponent in `{12, 13, 14, 15}` (zero denormals,
//       zero zeros, zero NaNs/Infs!). Both `AVX2_F16C_NOSPILL` (default when F16C is present, 15
//       live YMMs, zero spills) and `AVX2_BITF32_NOSPILL` (pure integer bit-shift/mask +
//       `vpxor(0x3F6C0000)` FP32 decode, 12 live YMMs, zero spills) decode 8 states at a time with
//       fused Phase 3+4 output Hadamard + BF16 writeback eliminating a full worker-pool barrier.
//   - 100% portable scalar fallback when AVX2+FMA is unavailable.

#include "optc/tiered_moe_cache.hpp"

#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__CUDA_ARCH__)
#  define OPTC_EXL3_CPU_X86_64 1
#  if defined(_MSC_VER)
#    include <intrin.h>
#    include <immintrin.h>
#  else
#    include <cpuid.h>
#    include <immintrin.h>
#  endif
#else
#  define OPTC_EXL3_CPU_X86_64 0
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace optc::exl3_cpu {

static constexpr uint32_t kMcgMult     = 0xCBAC1FEDu;
static constexpr float    kHad128Scale = 0.08838834764831845f; // 1 / sqrt(128)

// ============================================================================
// 0. CPU Feature Detection & Portable IEEE-754 FP16/BF16 Bit Helpers
// ============================================================================
inline bool cpu_supports_avx2_fma() noexcept {
#if OPTC_EXL3_CPU_X86_64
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

inline bool cpu_supports_f16c() noexcept {
#if OPTC_EXL3_CPU_X86_64
    static const bool supported = []() -> bool {
        if (!cpu_supports_avx2_fma()) return false;
        int regs[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
        __cpuidex(regs, 1, 0);
        return (regs[2] & (1 << 29)) != 0;
#else
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
        return (ecx & (1u << 29)) != 0;
#endif
    }();
    return supported;
#else
    return false;
#endif
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(float));
    return out;
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

inline uint16_t f32_to_bf16_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float decode_mcg_state_f32_scalar(uint16_t state) noexcept {
    const uint32_t p = static_cast<uint32_t>(state) * kMcgMult;
    const uint32_t hi_bits = ((p & 0x80000000u) | ((p >> 3) & 0x01FFE000u)) ^ 0x3F6C0000u;
    const uint32_t lo_bits = (((p << 16) & 0x80000000u) | ((p << 13) & 0x01FFE000u)) ^ 0x3F6C0000u;
    float fhi = 0.0f, flo = 0.0f;
    std::memcpy(&fhi, &hi_bits, sizeof(float));
    std::memcpy(&flo, &lo_bits, sizeof(float));
    return flo + fhi;
}

// ============================================================================
// 1. Persistent Lock-Free Spin-Barrier Worker Pool (Preemption-Safe)
// ============================================================================
class SpinBarrierWorkerPool {
public:
    explicit SpinBarrierWorkerPool(int num_threads = 0) {
        if (num_threads <= 0) {
            const char* env_t = std::getenv("OPTC_EXL3_CPU_THREADS");
            if (env_t && *env_t) {
                const int v = std::atoi(env_t);
                if (v > 0 && v <= 64) num_threads = v;
            }
        }
        if (num_threads <= 0) {
            const unsigned hc = std::thread::hardware_concurrency();
            // Default `min(16, hw_threads)`: empirically best E2E CPU+GPU overlap on i9-14900K +
            // RTX 5090 (1.38x on mixed pageable+pinned without starving CUDA/WDDM driver threads;
            // override via OPTC_EXL3_CPU_THREADS).
            num_threads = (hc > 16u) ? 16 : (hc > 0u ? static_cast<int>(hc) : 4);
        }
        num_threads_ = (std::max)(1, num_threads);
        if (num_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(num_threads_ - 1));
            for (int t = 1; t < num_threads_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~SpinBarrierWorkerPool() {
        stop_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_.fetch_add(1ULL, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    SpinBarrierWorkerPool(const SpinBarrierWorkerPool&) = delete;
    SpinBarrierWorkerPool& operator=(const SpinBarrierWorkerPool&) = delete;

    int num_threads() const noexcept { return num_threads_; }

    template <typename Fn>
    void parallel_for_threads(int max_workers, Fn&& fn) noexcept {
        const int active = (std::max)(1, (std::min)(num_threads_, max_workers));
        if (active == 1 || num_threads_ == 1) {
            fn(0, 1);
            return;
        }
        auto trampoline = [](void* ctx, int tid, int nt) noexcept {
            (*static_cast<Fn*>(ctx))(tid, nt);
        };
        cur_trampoline_ = trampoline;
        cur_ctx_        = &fn;
        active_workers_ = active;
        pending_.store(num_threads_ - 1, std::memory_order_release);
        gen_.fetch_add(1ULL, std::memory_order_seq_cst);
        if (sleeping_count_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        fn(0, active);

        int spin = 0;
        while (pending_.load(std::memory_order_acquire) != 0) {
            if (spin < kJoinSpinIters) {
                ++spin;
#if OPTC_EXL3_CPU_X86_64
                _mm_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }
        cur_trampoline_ = nullptr;
        cur_ctx_        = nullptr;
    }

    template <typename Fn>
    void parallel_for_dynamic(int total_items, int chunk_size, Fn&& fn) noexcept {
        if (total_items <= 0) return;
        const int cs = (std::max)(1, chunk_size);
        const int num_chunks = (total_items + cs - 1) / cs;
        if (num_chunks <= 1 || num_threads_ == 1) {
            fn(0, total_items);
            return;
        }
        alignas(64) std::atomic<int> cursor{0};
        parallel_for_threads(num_chunks, [&](int /*tid*/, int /*nt*/) noexcept {
            for (;;) {
                const int beg = cursor.fetch_add(cs, std::memory_order_relaxed);
                if (beg >= total_items) break;
                const int end = (std::min)(total_items, beg + cs);
                fn(beg, end);
            }
        });
    }

private:
    static constexpr int kSpinBeforePark = 4096; // Brief lock-free spin across back-to-back layers
    static constexpr int kJoinSpinIters  = 2048; // Yield if OS preempts a worker (prevents livelock)

    void worker_loop(int tid) noexcept {
        uint64_t seen_gen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen_gen && !stop_.load(std::memory_order_acquire)) {
                for (int sp = 0; sp < kSpinBeforePark; ++sp) {
                    g = gen_.load(std::memory_order_acquire);
                    if (g != seen_gen || stop_.load(std::memory_order_acquire)) break;
#if OPTC_EXL3_CPU_X86_64
                    _mm_pause();
#endif
                }
            }
            if (g == seen_gen && !stop_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_count_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_seq_cst) ||
                           gen_.load(std::memory_order_seq_cst) != seen_gen;
                });
                sleeping_count_.fetch_sub(1, std::memory_order_relaxed);
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen_gen = g;

            const int active = active_workers_;
            auto tramp = cur_trampoline_;
            void* ctx  = cur_ctx_;
            if (tid < active && tramp != nullptr) {
                tramp(ctx, tid, active);
            }
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }

    int                      num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex               mu_;
    std::condition_variable  cv_;
    alignas(64) std::atomic<bool>     stop_{false};
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int>      pending_{0};
    alignas(64) std::atomic<int>      sleeping_count_{0};
    int                               active_workers_ = 1;
    void (*cur_trampoline_)(void*, int, int) noexcept = nullptr;
    void*                             cur_ctx_ = nullptr;
};

// ============================================================================
// 2. Execution Kernel Mode Selector (for Step 5c Roofline Microbenchmarking)
// ============================================================================
enum class Exl3CpuKernelMode : uint8_t {
    AVX2_BITF32_NOSPILL = 0, // FASTEST: Zero-LUT, zero-F16C, zero-spill direct-bit FP32 AVX2 (12 YMMs live!)
    AVX2_F16C_NOSPILL   = 1, // F16C vcvtph2ps ALU, zero-spill (15 YMMs live)
    SCALAR_LUT64K_FMA   = 2, // 65536-entry FP32 LUT (256 KiB) with direct indexed scalar FMA
    SCALAR_REF          = 3, // Portable scalar reference
};

// ============================================================================
// 3. CpuAvx2Exl3McgExecutor — High-Speed T=1 EXL3_MCG (`bits_x2=4`) Executor
// ============================================================================
class CpuAvx2Exl3McgExecutor {
public:
    explicit CpuAvx2Exl3McgExecutor(int num_threads = 0, bool allow_avx2 = true)
        : pool_(num_threads),
          use_avx2_(allow_avx2 && cpu_supports_avx2_fma()),
          use_f16c_(allow_avx2 && cpu_supports_f16c()) {}

    bool using_avx2() const noexcept { return use_avx2_; }
    int  num_threads() const noexcept { return pool_.num_threads(); }
    SpinBarrierWorkerPool& pool() noexcept { return pool_; }

    static bool can_execute(const optc::tiered_moe::TieredMoeShape& shape) noexcept {
        return shape.valid() &&
               shape.quant_kind == optc::tiered_moe::SlabQuantKind::EXL3_MCG &&
               shape.exl3_bits_x2 == 4;
    }

    static const float* mcg_lut_f32() noexcept {
        static const std::vector<float> lut = []() {
            std::vector<float> t(65536);
            for (int i = 0; i < 65536; ++i) {
                t[static_cast<size_t>(i)] = decode_mcg_state_f32_scalar(static_cast<uint16_t>(i));
            }
            return t;
        }();
        return lut.data();
    }

    static inline void fwht_128_scalar(float* x) noexcept {
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float a = x[i + j];
                    const float b = x[i + j + len];
                    x[i + j]       = a + b;
                    x[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) x[i] *= kHad128Scale;
    }

#if OPTC_EXL3_CPU_X86_64
#if !defined(_MSC_VER)
    __attribute__((target("avx2,fma,f16c")))
#endif
    static inline void fwht_128_avx2(
        const float*    in,
        float*          out,
        const uint16_t* pre_f16,
        const uint16_t* post_f16,
        bool            has_f16c
    ) noexcept {
        const __m256 sign1 = _mm256_castsi256_ps(_mm256_setr_epi32(
            0, int(0x80000000u), 0, int(0x80000000u), 0, int(0x80000000u), 0, int(0x80000000u)));
        const __m256 sign2 = _mm256_castsi256_ps(_mm256_setr_epi32(
            0, 0, int(0x80000000u), int(0x80000000u), 0, 0, int(0x80000000u), int(0x80000000u)));
        const __m256 sign4 = _mm256_castsi256_ps(_mm256_setr_epi32(
            0, 0, 0, 0, int(0x80000000u), int(0x80000000u), int(0x80000000u), int(0x80000000u)));

        auto load_f16_8 = [&](const uint16_t* p) noexcept -> __m256 {
            if (has_f16c) {
                return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
            }
            alignas(32) float tmp[8];
            for (int k = 0; k < 8; ++k) tmp[k] = fp16_bits_to_f32(p[k]);
            return _mm256_load_ps(tmp);
        };

        __m256 v[16];
        for (int i = 0; i < 16; ++i) {
            __m256 x = _mm256_loadu_ps(in + i * 8);
            if (pre_f16 != nullptr) {
                x = _mm256_mul_ps(x, load_f16_8(pre_f16 + i * 8));
            }
            __m256 sw = _mm256_permute_ps(x, 0xB1);
            x = _mm256_add_ps(sw, _mm256_xor_ps(x, sign1));
            sw = _mm256_permute_ps(x, 0x4E);
            x = _mm256_add_ps(sw, _mm256_xor_ps(x, sign2));
            sw = _mm256_permute2f128_ps(x, x, 0x01);
            v[i] = _mm256_add_ps(sw, _mm256_xor_ps(x, sign4));
        }

        for (int step = 1; step < 16; step <<= 1) {
            for (int i = 0; i < 16; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    const __m256 a = v[i + j];
                    const __m256 b = v[i + j + step];
                    v[i + j]        = _mm256_add_ps(a, b);
                    v[i + j + step] = _mm256_sub_ps(a, b);
                }
            }
        }

        const __m256 vsc = _mm256_set1_ps(kHad128Scale);
        for (int i = 0; i < 16; ++i) {
            __m256 y = _mm256_mul_ps(v[i], vsc);
            if (post_f16 != nullptr) {
                y = _mm256_mul_ps(y, load_f16_8(post_f16 + i * 8));
            }
            _mm256_storeu_ps(out + i * 8, y);
        }
    }

    // Pack `x_had[K]` into `[K/16, 8, 2]` 64-bit float pairs (64 B per 16-elem K-slice = 12 KiB for K=3072)
    static inline void pack_x_had_pairs(const float* x_had, double* x_pairs, int K) noexcept {
        const int k_tiles = K >> 4;
        for (int kt = 0; kt < k_tiles; ++kt) {
            const float* x = x_had + static_cast<size_t>(kt) * 16u;
            float*       p = reinterpret_cast<float*>(x_pairs + static_cast<size_t>(kt) * 8u);
            p[0]  = x[0];  p[1]  = x[4];
            p[2]  = x[1];  p[3]  = x[5];
            p[4]  = x[8];  p[5]  = x[12];
            p[6]  = x[9];  p[7]  = x[13];
            p[8]  = x[2];  p[9]  = x[6];
            p[10] = x[3];  p[11] = x[7];
            p[12] = x[10]; p[13] = x[14];
            p[14] = x[11]; p[15] = x[15];
        }
    }

    static inline void pack_x_had_quads(const float* x_had, float* x_packed, int K) noexcept {
        const int k_tiles = K >> 4;
        for (int kt = 0; kt < k_tiles; ++kt) {
            const float* x = x_had + static_cast<size_t>(kt) * 16u;
            float*       p = x_packed + static_cast<size_t>(kt) * 32u;
            auto setq = [&](int idx, float a, float b) noexcept {
                float* q = p + idx * 4;
                q[0] = a; q[1] = a; q[2] = b; q[3] = b;
            };
            setq(0, x[0],  x[4]);
            setq(1, x[1],  x[5]);
            setq(2, x[8],  x[12]);
            setq(3, x[9],  x[13]);
            setq(4, x[2],  x[6]);
            setq(5, x[3],  x[7]);
            setq(6, x[10], x[14]);
            setq(7, x[11], x[15]);
        }
    }

#if !defined(_MSC_VER)
    __attribute__((target("avx2,fma")))
#endif
    static inline __m256 mcg_decode8_bitf32_avx2(
        __m256i st,
        __m256i v_mult,
        __m256i v_sign,
        __m256i v_pay,
        __m256i v_f32_xor
    ) noexcept {
        const __m256i p = _mm256_mullo_epi32(st, v_mult);
        const __m256i hi = _mm256_xor_si256(
            _mm256_or_si256(_mm256_and_si256(p, v_sign),
                            _mm256_and_si256(_mm256_srli_epi32(p, 3), v_pay)),
            v_f32_xor);
        const __m256i lo = _mm256_xor_si256(
            _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(p, 16), v_sign),
                            _mm256_and_si256(_mm256_slli_epi32(p, 13), v_pay)),
            v_f32_xor);
        return _mm256_add_ps(_mm256_castsi256_ps(lo), _mm256_castsi256_ps(hi));
    }

#if !defined(_MSC_VER)
    __attribute__((target("avx2,fma")))
#endif
    static inline void flush4_pairs_avx2(__m256 a, float* dst) noexcept {
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, a);
        dst[0] = tmp[0] + tmp[1];
        dst[1] = tmp[2] + tmp[3];
        dst[2] = tmp[4] + tmp[5];
        dst[3] = tmp[6] + tmp[7];
    }

    // Kernel Mode 0 (FASTEST, Default): Zero-spill direct-bit FP32 AVX2 (only 12 YMMs live!)
#if !defined(_MSC_VER)
    __attribute__((target("avx2,fma")))
#endif
    static void gemv_ntile_bitf32_nospill_avx2(
        const uint16_t* trellis,
        const double*   x_pairs,
        float*          z_out_16,
        int             k_tiles,
        int             n_tiles,
        int             nt
    ) noexcept {
        const __m256i v_mult    = _mm256_set1_epi32(static_cast<int>(kMcgMult));
        const __m256i v_sign    = _mm256_set1_epi32(static_cast<int>(0x80000000u));
        const __m256i v_pay     = _mm256_set1_epi32(static_cast<int>(0x01FFE000u));
        const __m256i v_f32_xor = _mm256_set1_epi32(static_cast<int>(0x3F6C0000u));
        const __m256i v_0xffff  = _mm256_set1_epi32(0xFFFF);

        __m256 hi0 = _mm256_setzero_ps(), hi1 = _mm256_setzero_ps();
        __m256 lo0 = _mm256_setzero_ps(), lo1 = _mm256_setzero_ps();

        const size_t row_stride_u32 = static_cast<size_t>(n_tiles) * 16u;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(trellis) + static_cast<size_t>(nt) * 16u;

        for (int kt = 0; kt < k_tiles; ++kt) {
            if (kt + 6 < k_tiles) {
                _mm_prefetch(reinterpret_cast<const char*>(p + 6u * row_stride_u32), _MM_HINT_T0);
            }
            const double* xp = x_pairs + static_cast<size_t>(kt) * 8u;

            // Even lanes first (frees v0/v1 immediately -> keeps live YMMs at 12 <= 16!)
            {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
                const __m256i prev0 = _mm256_alignr_epi8(v0, _mm256_permute2x128_si256(v1, v0, 0x21), 12);
                const __m256i prev1 = _mm256_alignr_epi8(v1, _mm256_permute2x128_si256(v0, v1, 0x21), 12);
                __m256i b0 = _mm256_or_si256(_mm256_slli_epi32(prev0, 16), _mm256_srli_epi32(v0, 16));
                __m256i b1 = _mm256_or_si256(_mm256_slli_epi32(prev1, 16), _mm256_srli_epi32(v1, 16));

                auto step = [&](int xi, __m256& c0, __m256& c1, bool sh) noexcept {
                    const __m256 vx = _mm256_castpd_ps(_mm256_broadcast_sd(xp + xi));
                    c0 = _mm256_fmadd_ps(mcg_decode8_bitf32_avx2(_mm256_and_si256(b0, v_0xffff), v_mult, v_sign, v_pay, v_f32_xor), vx, c0);
                    c1 = _mm256_fmadd_ps(mcg_decode8_bitf32_avx2(_mm256_and_si256(b1, v_0xffff), v_mult, v_sign, v_pay, v_f32_xor), vx, c1);
                    if (sh) {
                        b0 = _mm256_srli_epi32(b0, 2);
                        b1 = _mm256_srli_epi32(b1, 2);
                    }
                };
                step(3, hi0, hi1, true);
                step(2, hi0, hi1, true);
                step(1, hi0, hi1, true);
                step(0, hi0, hi1, true);
                step(3, lo0, lo1, true);
                step(2, lo0, lo1, true);
                step(1, lo0, lo1, true);
                step(0, lo0, lo1, false);
            }

            // Odd lanes (re-loads from L1D cache line)
            {
                __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
                __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));

                auto step = [&](int xi, __m256& c0, __m256& c1, bool sh) noexcept {
                    const __m256 vx = _mm256_castpd_ps(_mm256_broadcast_sd(xp + xi));
                    c0 = _mm256_fmadd_ps(mcg_decode8_bitf32_avx2(_mm256_and_si256(b0, v_0xffff), v_mult, v_sign, v_pay, v_f32_xor), vx, c0);
                    c1 = _mm256_fmadd_ps(mcg_decode8_bitf32_avx2(_mm256_and_si256(b1, v_0xffff), v_mult, v_sign, v_pay, v_f32_xor), vx, c1);
                    if (sh) {
                        b0 = _mm256_srli_epi32(b0, 2);
                        b1 = _mm256_srli_epi32(b1, 2);
                    }
                };
                step(7, hi0, hi1, true);
                step(6, hi0, hi1, true);
                step(5, hi0, hi1, true);
                step(4, hi0, hi1, true);
                step(7, lo0, lo1, true);
                step(6, lo0, lo1, true);
                step(5, lo0, lo1, true);
                step(4, lo0, lo1, false);
            }

            p += row_stride_u32;
        }

        flush4_pairs_avx2(lo0, z_out_16 + 0);
        flush4_pairs_avx2(lo1, z_out_16 + 4);
        flush4_pairs_avx2(hi0, z_out_16 + 8);
        flush4_pairs_avx2(hi1, z_out_16 + 12);
    }

    // Kernel Mode 1: F16C ALU zero-spill comparison path
#if !defined(_MSC_VER)
    __attribute__((target("avx2,fma,f16c")))
#endif
    static void gemv_ntile_f16c_nospill_avx2(
        const uint16_t* trellis,
        const float*    x_packed,
        float*          z_out_16,
        int             k_tiles,
        int             n_tiles,
        int             nt
    ) noexcept {
        const __m256i v_mult   = _mm256_set1_epi32(static_cast<int>(kMcgMult));
        const __m256i v_mask   = _mm256_set1_epi32(static_cast<int>(0x8fff8fffu));
        const __m256i v_xor    = _mm256_set1_epi32(static_cast<int>(0x3b603b60u));
        const __m256i v_0xffff = _mm256_set1_epi32(0xFFFF);

        __m256 ah01 = _mm256_setzero_ps(), ah23 = _mm256_setzero_ps(), ah45 = _mm256_setzero_ps(), ah67 = _mm256_setzero_ps();
        __m256 al01 = _mm256_setzero_ps(), al23 = _mm256_setzero_ps(), al45 = _mm256_setzero_ps(), al67 = _mm256_setzero_ps();
        const size_t row_stride_u32 = static_cast<size_t>(n_tiles) * 16u;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(trellis) + static_cast<size_t>(nt) * 16u;

        auto dec_fma = [&](__m256i st, __m256 vx, __m256& a0, __m256& a1) noexcept {
            __m256i x = _mm256_mullo_epi32(st, v_mult);
            x = _mm256_xor_si256(_mm256_and_si256(x, v_mask), v_xor);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(x)), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(x, 1)), vx, a1);
        };

        for (int kt = 0; kt < k_tiles; ++kt) {
            if (kt + 6 < k_tiles) {
                _mm_prefetch(reinterpret_cast<const char*>(p + 6u * row_stride_u32), _MM_HINT_T0);
            }
            const float* xp = x_packed + static_cast<size_t>(kt) * 32u;
            {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
                const __m256i prev0 = _mm256_alignr_epi8(v0, _mm256_permute2x128_si256(v1, v0, 0x21), 12);
                const __m256i prev1 = _mm256_alignr_epi8(v1, _mm256_permute2x128_si256(v0, v1, 0x21), 12);
                __m256i b0 = _mm256_or_si256(_mm256_slli_epi32(prev0, 16), _mm256_srli_epi32(v0, 16));
                __m256i b1 = _mm256_or_si256(_mm256_slli_epi32(prev1, 16), _mm256_srli_epi32(v1, 16));
                auto sp = [&](int off, __m256& a01, __m256& a23, __m256& a45, __m256& a67, bool sh) noexcept {
                    const __m256 vx = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp + off));
                    dec_fma(_mm256_and_si256(b0, v_0xffff), vx, a01, a23);
                    dec_fma(_mm256_and_si256(b1, v_0xffff), vx, a45, a67);
                    if (sh) { b0 = _mm256_srli_epi32(b0, 2); b1 = _mm256_srli_epi32(b1, 2); }
                };
                sp(12, ah01, ah23, ah45, ah67, true); sp(8, ah01, ah23, ah45, ah67, true);
                sp(4,  ah01, ah23, ah45, ah67, true); sp(0, ah01, ah23, ah45, ah67, true);
                sp(12, al01, al23, al45, al67, true); sp(8, al01, al23, al45, al67, true);
                sp(4,  al01, al23, al45, al67, true); sp(0, al01, al23, al45, al67, false);
            }
            {
                __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
                __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
                auto sp = [&](int off, __m256& a01, __m256& a23, __m256& a45, __m256& a67, bool sh) noexcept {
                    const __m256 vx = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp + off));
                    dec_fma(_mm256_and_si256(b0, v_0xffff), vx, a01, a23);
                    dec_fma(_mm256_and_si256(b1, v_0xffff), vx, a45, a67);
                    if (sh) { b0 = _mm256_srli_epi32(b0, 2); b1 = _mm256_srli_epi32(b1, 2); }
                };
                sp(28, ah01, ah23, ah45, ah67, true); sp(24, ah01, ah23, ah45, ah67, true);
                sp(20, ah01, ah23, ah45, ah67, true); sp(16, ah01, ah23, ah45, ah67, true);
                sp(28, al01, al23, al45, al67, true); sp(24, al01, al23, al45, al67, true);
                sp(20, al01, al23, al45, al67, true); sp(16, al01, al23, al45, al67, false);
            }
            p += row_stride_u32;
        }

        auto h2 = [](__m256 a, float& o0, float& o1) noexcept {
            __m128 lo = _mm256_castps256_ps128(a), hi = _mm256_extractf128_ps(a, 1);
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo)); lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1)); o0 = _mm_cvtss_f32(lo);
            hi = _mm_add_ps(hi, _mm_movehl_ps(hi, hi)); hi = _mm_add_ss(hi, _mm_shuffle_ps(hi, hi, 1)); o1 = _mm_cvtss_f32(hi);
        };
        h2(al01, z_out_16[0],  z_out_16[1]);
        h2(al23, z_out_16[2],  z_out_16[3]);
        h2(al45, z_out_16[4],  z_out_16[5]);
        h2(al67, z_out_16[6],  z_out_16[7]);
        h2(ah01, z_out_16[8],  z_out_16[9]);
        h2(ah23, z_out_16[10], z_out_16[11]);
        h2(ah45, z_out_16[12], z_out_16[13]);
        h2(ah67, z_out_16[14], z_out_16[15]);
    }
#endif

    // Kernel Mode 2: 65536-entry FP32 LUT (`256 KiB` L2-hot) with direct indexed scalar FMA
    static void gemv_ntile_lut64k_scalar_fma(
        const uint16_t* trellis,
        const float*    x_had,
        const float*    lut,
        float*          z_out_16,
        int             k_tiles,
        int             n_tiles,
        int             nt
    ) noexcept {
        float acc[16] = {};
        const size_t row_stride_u32 = static_cast<size_t>(n_tiles) * 16u;
        const uint32_t* base = reinterpret_cast<const uint32_t*>(trellis) + static_cast<size_t>(nt) * 16u;

        for (int kt = 0; kt < k_tiles; ++kt) {
            const uint32_t* ptr = base + static_cast<size_t>(kt) * row_stride_u32;
            const float* x = x_had + static_cast<size_t>(kt) * 16u;
            uint32_t prev = ptr[15];
            for (int i = 0; i < 16; ++i) {
                const uint32_t cur = ptr[i];
                const uint32_t be  = (prev << 16) | (cur >> 16);
                const uint32_t bo  = cur;
                prev = cur;

                const int c0  = i >> 1;
                const int re0 = (i & 1) ? 4 : 0;
                const int ro0 = re0 + 2;

                acc[c0 + 8] = std::fmaf(lut[be & 0xFFFFu],         x[re0 + 9], acc[c0 + 8]);
                acc[c0 + 8] = std::fmaf(lut[(be >> 2) & 0xFFFFu],  x[re0 + 8], acc[c0 + 8]);
                acc[c0 + 8] = std::fmaf(lut[(be >> 4) & 0xFFFFu],  x[re0 + 1], acc[c0 + 8]);
                acc[c0 + 8] = std::fmaf(lut[(be >> 6) & 0xFFFFu],  x[re0 + 0], acc[c0 + 8]);
                acc[c0 + 0] = std::fmaf(lut[(be >> 8) & 0xFFFFu],  x[re0 + 9], acc[c0 + 0]);
                acc[c0 + 0] = std::fmaf(lut[(be >> 10) & 0xFFFFu], x[re0 + 8], acc[c0 + 0]);
                acc[c0 + 0] = std::fmaf(lut[(be >> 12) & 0xFFFFu], x[re0 + 1], acc[c0 + 0]);
                acc[c0 + 0] = std::fmaf(lut[(be >> 14) & 0xFFFFu], x[re0 + 0], acc[c0 + 0]);

                acc[c0 + 8] = std::fmaf(lut[bo & 0xFFFFu],         x[ro0 + 9], acc[c0 + 8]);
                acc[c0 + 8] = std::fmaf(lut[(bo >> 2) & 0xFFFFu],  x[ro0 + 8], acc[c0 + 8]);
                acc[c0 + 8] = std::fmaf(lut[(bo >> 4) & 0xFFFFu],  x[ro0 + 1], acc[c0 + 8]);
                acc[c0 + 8] = std::fmaf(lut[(bo >> 6) & 0xFFFFu],  x[ro0 + 0], acc[c0 + 8]);
                acc[c0 + 0] = std::fmaf(lut[(bo >> 8) & 0xFFFFu],  x[ro0 + 9], acc[c0 + 0]);
                acc[c0 + 0] = std::fmaf(lut[(bo >> 10) & 0xFFFFu], x[ro0 + 8], acc[c0 + 0]);
                acc[c0 + 0] = std::fmaf(lut[(bo >> 12) & 0xFFFFu], x[ro0 + 1], acc[c0 + 0]);
                acc[c0 + 0] = std::fmaf(lut[(bo >> 14) & 0xFFFFu], x[ro0 + 0], acc[c0 + 0]);
            }
        }
        for (int c = 0; c < 16; ++c) z_out_16[c] = acc[c];
    }

    // Kernel Mode 3: Portable scalar reference
    static void gemv_ntile_scalar(
        const uint16_t* trellis,
        const float*    x_had,
        float*          z_out_16,
        int             k_tiles,
        int             n_tiles,
        int             nt
    ) noexcept {
        float acc[16] = {};
        const size_t row_stride_u32 = static_cast<size_t>(n_tiles) * 16u;
        const uint32_t* base = reinterpret_cast<const uint32_t*>(trellis) + static_cast<size_t>(nt) * 16u;

        for (int kt = 0; kt < k_tiles; ++kt) {
            const uint32_t* ptr = base + static_cast<size_t>(kt) * row_stride_u32;
            const float* x = x_had + static_cast<size_t>(kt) * 16u;
            for (int lane = 0; lane < 32; ++lane) {
                const int t_off = lane << 3;
                const uint32_t i1 = static_cast<uint32_t>(t_off >> 4);
                const uint32_t i0 = (i1 + 15u) & 15u;
                const uint32_t sh = static_cast<uint32_t>(((~t_off) & 8) << 1);
                const uint64_t merged = (static_cast<uint64_t>(ptr[i0]) << 32) | static_cast<uint64_t>(ptr[i1]);
                const uint32_t b = static_cast<uint32_t>(merged >> sh);

                const int r0 = (lane & 3) << 1;
                const int c0 = lane >> 2;

                acc[c0 + 8] = std::fmaf(decode_mcg_state_f32_scalar(static_cast<uint16_t>(b & 0xFFFFu)),         x[r0 + 9], acc[c0 + 8]);
                acc[c0 + 8] = std::fmaf(decode_mcg_state_f32_scalar(static_cast<uint16_t>((b >> 2) & 0xFFFFu)),  x[r0 + 8], acc[c0 + 8]);
                acc[c0 + 8] = std::fmaf(decode_mcg_state_f32_scalar(static_cast<uint16_t>((b >> 4) & 0xFFFFu)),  x[r0 + 1], acc[c0 + 8]);
                acc[c0 + 8] = std::fmaf(decode_mcg_state_f32_scalar(static_cast<uint16_t>((b >> 6) & 0xFFFFu)),  x[r0 + 0], acc[c0 + 8]);
                acc[c0 + 0] = std::fmaf(decode_mcg_state_f32_scalar(static_cast<uint16_t>((b >> 8) & 0xFFFFu)),  x[r0 + 9], acc[c0 + 0]);
                acc[c0 + 0] = std::fmaf(decode_mcg_state_f32_scalar(static_cast<uint16_t>((b >> 10) & 0xFFFFu)), x[r0 + 8], acc[c0 + 0]);
                acc[c0 + 0] = std::fmaf(decode_mcg_state_f32_scalar(static_cast<uint16_t>((b >> 12) & 0xFFFFu)), x[r0 + 1], acc[c0 + 0]);
                acc[c0 + 0] = std::fmaf(decode_mcg_state_f32_scalar(static_cast<uint16_t>((b >> 14) & 0xFFFFu)), x[r0 + 0], acc[c0 + 0]);
            }
        }
        for (int c = 0; c < 16; ++c) z_out_16[c] = acc[c];
    }

    void apply_had128(const float* in, float* out, const uint16_t* pre_f16, const uint16_t* post_f16, int dim) const noexcept {
        const int blocks = dim >> 7;
        for (int b = 0; b < blocks; ++b) {
            const int off = b << 7;
#if OPTC_EXL3_CPU_X86_64
            if (use_avx2_) {
                fwht_128_avx2(in + off, out + off,
                              pre_f16 ? (pre_f16 + off) : nullptr,
                              post_f16 ? (post_f16 + off) : nullptr,
                              use_f16c_);
                continue;
            }
#endif
            for (int i = 0; i < 128; ++i) {
                float v = in[off + i];
                if (pre_f16) v *= fp16_bits_to_f32(pre_f16[off + i]);
                out[off + i] = v;
            }
            fwht_128_scalar(out + off);
            if (post_f16) {
                for (int i = 0; i < 128; ++i) {
                    out[off + i] *= fp16_bits_to_f32(post_f16[off + i]);
                }
            }
        }
    }

    void gemv_f32(
        const float*    x_f32,
        const uint16_t* trellis,
        const uint16_t* suh_f16,
        const uint16_t* svh_f16,
        float*          y_f32,
        int             K,
        int             N,
        Exl3CpuKernelMode mode = Exl3CpuKernelMode::AVX2_F16C_NOSPILL
    ) {
        const int k_tiles = K >> 4;
        const int n_tiles = N >> 4;
        Exl3CpuKernelMode eff_mode = use_avx2_ ? mode : Exl3CpuKernelMode::SCALAR_REF;
        if (eff_mode == Exl3CpuKernelMode::AVX2_F16C_NOSPILL && !use_f16c_) {
            eff_mode = Exl3CpuKernelMode::AVX2_BITF32_NOSPILL;
        }

        ensure_scratch(1, K, N);
        float*  x_had    = scratch_x_had_.data();
        double* x_pairs  = scratch_x_pairs_.data();
        float*  x_packed = scratch_x_packed_.data();
        float*  z_buf    = scratch_z_gate_.data();

        apply_had128(x_f32, x_had, suh_f16, nullptr, K);
#if OPTC_EXL3_CPU_X86_64
        if (eff_mode == Exl3CpuKernelMode::AVX2_BITF32_NOSPILL) {
            pack_x_had_pairs(x_had, x_pairs, K);
        } else if (eff_mode == Exl3CpuKernelMode::AVX2_F16C_NOSPILL) {
            pack_x_had_quads(x_had, x_packed, K);
        }
#else
        (void)x_pairs; (void)x_packed;
#endif
        const float* lut = (eff_mode == Exl3CpuKernelMode::SCALAR_LUT64K_FMA) ? mcg_lut_f32() : nullptr;

        pool_.parallel_for_dynamic(n_tiles, 2, [&](int beg, int end) noexcept {
            for (int nt = beg; nt < end; ++nt) {
#if OPTC_EXL3_CPU_X86_64
                if (eff_mode == Exl3CpuKernelMode::AVX2_BITF32_NOSPILL) {
                    gemv_ntile_bitf32_nospill_avx2(trellis, x_pairs, z_buf + nt * 16, k_tiles, n_tiles, nt);
                } else if (eff_mode == Exl3CpuKernelMode::AVX2_F16C_NOSPILL) {
                    gemv_ntile_f16c_nospill_avx2(trellis, x_packed, z_buf + nt * 16, k_tiles, n_tiles, nt);
                } else
#endif
                if (eff_mode == Exl3CpuKernelMode::SCALAR_LUT64K_FMA) {
                    gemv_ntile_lut64k_scalar_fma(trellis, x_had, lut, z_buf + nt * 16, k_tiles, n_tiles, nt);
                } else {
                    gemv_ntile_scalar(trellis, x_had, z_buf + nt * 16, k_tiles, n_tiles, nt);
                }
            }
        });

        apply_had128(z_buf, y_f32, nullptr, svh_f16, N);
    }

    // Batch-execute `num_cold` T=1 EXL3_MCG (`bits_x2=4`) experts with minimal barriers!
    void run_experts_t1_bf16(
        const optc::tiered_moe::TieredMoeShape&   shape,
        const optc::tiered_moe::ExpertSlotLayout& layout,
        const uint8_t* const*                     slab_ptrs,
        int                                       num_cold,
        const uint16_t*                           x_bf16,
        uint16_t*                                 y_bf16_out,
        Exl3CpuKernelMode                         mode = Exl3CpuKernelMode::AVX2_F16C_NOSPILL
    ) {
        if (num_cold <= 0) return;
        const int H = shape.hidden_dim;
        const int I = shape.inter_dim;
        const int h_tiles = H >> 4;
        const int i_tiles = I >> 4;
        const bool is_swiglu = (shape.act == optc::tiered_moe::MoeActivationKind::SWIGLU);
        Exl3CpuKernelMode eff_mode = use_avx2_ ? mode : Exl3CpuKernelMode::SCALAR_REF;
        if (eff_mode == Exl3CpuKernelMode::AVX2_F16C_NOSPILL && !use_f16c_) {
            eff_mode = Exl3CpuKernelMode::AVX2_BITF32_NOSPILL;
        }
        const float* lut = (eff_mode == Exl3CpuKernelMode::SCALAR_LUT64K_FMA) ? mcg_lut_f32() : nullptr;

        ensure_scratch(num_cold, H, I);

        float* x_f32 = scratch_x_f32_.data();
        convert_bf16_to_f32(x_bf16, x_f32, H);

        // Phase 0: Pre-rotate x_f32 with each expert's gate_suh & up_suh
        const int n_pre_mats = num_cold * (is_swiglu ? 2 : 1);
#if OPTC_EXL3_CPU_X86_64
        const size_t x_pair_h_stride = static_cast<size_t>(h_tiles) * 8u;
        const size_t x_pair_i_stride = static_cast<size_t>(i_tiles) * 8u;
        const size_t x_pack_h_stride = static_cast<size_t>(h_tiles) * 32u;
#endif

        auto do_pre = [&](int m) noexcept {
            const int c = is_swiglu ? (m >> 1) : m;
            const bool is_up = is_swiglu ? ((m & 1) != 0) : true;
            const uint8_t* slab = slab_ptrs[c];
            const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                slab + (is_up ? layout.up_suh_off : layout.gate_suh_off));
            float* xh = scratch_x_had_.data() + static_cast<size_t>(m) * static_cast<size_t>(H);
            apply_had128(x_f32, xh, suh, nullptr, H);
#if OPTC_EXL3_CPU_X86_64
            if (eff_mode == Exl3CpuKernelMode::AVX2_BITF32_NOSPILL) {
                pack_x_had_pairs(xh, scratch_x_pairs_.data() + static_cast<size_t>(m) * x_pair_h_stride, H);
            } else if (eff_mode == Exl3CpuKernelMode::AVX2_F16C_NOSPILL) {
                pack_x_had_quads(xh, scratch_x_packed_.data() + static_cast<size_t>(m) * x_pack_h_stride, H);
            }
#endif
        };
        if (n_pre_mats <= 4) {
            for (int m = 0; m < n_pre_mats; ++m) do_pre(m);
        } else {
            pool_.parallel_for_dynamic(n_pre_mats, 1, [&](int beg, int end) noexcept {
                for (int m = beg; m < end; ++m) do_pre(m);
            });
        }

        // Phase 1: Gate + Up GEMV across all `num_cold` experts in ONE dynamic parallel sweep!
        const int total_it = n_pre_mats * i_tiles;
        pool_.parallel_for_dynamic(total_it, 2, [&](int beg, int end) noexcept {
            for (int idx = beg; idx < end; ++idx) {
                const int m  = idx / i_tiles;
                const int nt = idx - m * i_tiles;
                const int c  = is_swiglu ? (m >> 1) : m;
                const bool is_up = is_swiglu ? ((m & 1) != 0) : true;
                const uint8_t* slab = slab_ptrs[c];
                const uint16_t* tr = reinterpret_cast<const uint16_t*>(
                    slab + (is_up ? layout.up_trellis_off : layout.gate_trellis_off));
                const float* xh = scratch_x_had_.data() + static_cast<size_t>(m) * static_cast<size_t>(H);
                float* zb = (is_up ? scratch_z_up_.data() : scratch_z_gate_.data()) +
                            static_cast<size_t>(c) * static_cast<size_t>(I) + static_cast<size_t>(nt) * 16u;
#if OPTC_EXL3_CPU_X86_64
                if (eff_mode == Exl3CpuKernelMode::AVX2_BITF32_NOSPILL) {
                    const double* xp = scratch_x_pairs_.data() + static_cast<size_t>(m) * x_pair_h_stride;
                    gemv_ntile_bitf32_nospill_avx2(tr, xp, zb, h_tiles, i_tiles, nt);
                } else if (eff_mode == Exl3CpuKernelMode::AVX2_F16C_NOSPILL) {
                    const float* xq = scratch_x_packed_.data() + static_cast<size_t>(m) * x_pack_h_stride;
                    gemv_ntile_f16c_nospill_avx2(tr, xq, zb, h_tiles, i_tiles, nt);
                } else
#endif
                if (eff_mode == Exl3CpuKernelMode::SCALAR_LUT64K_FMA) {
                    gemv_ntile_lut64k_scalar_fma(tr, xh, lut, zb, h_tiles, i_tiles, nt);
                } else {
                    gemv_ntile_scalar(tr, xh, zb, h_tiles, i_tiles, nt);
                }
            }
        });

        // Phase 2: Output FWHT128 + svh + SwiGLU + down_suh + FWHT128 + pair-pack
        const int i_blocks128 = I >> 7;
        const int total_mid_b = num_cold * i_blocks128;
        auto do_mid_blk = [&](int idx) noexcept {
            alignas(32) float g_tmp[128];
            alignas(32) float u_tmp[128];
            const int c   = idx / i_blocks128;
            const int blk = idx - c * i_blocks128;
            const int off = blk << 7;
            const uint8_t* slab = slab_ptrs[c];

            const uint16_t* up_svh = reinterpret_cast<const uint16_t*>(slab + layout.up_svh_off) + off;
            const float* zu = scratch_z_up_.data() + static_cast<size_t>(c) * static_cast<size_t>(I) + off;
            apply_had128(zu, u_tmp, nullptr, up_svh, 128);

            if (is_swiglu) {
                const uint16_t* gate_svh = reinterpret_cast<const uint16_t*>(slab + layout.gate_svh_off) + off;
                const float* zg = scratch_z_gate_.data() + static_cast<size_t>(c) * static_cast<size_t>(I) + off;
                apply_had128(zg, g_tmp, nullptr, gate_svh, 128);
                for (int i = 0; i < 128; ++i) {
                    const float gv = g_tmp[i];
                    const float sig = 1.0f / (1.0f + std::exp(-gv));
                    u_tmp[i] = (gv * sig) * u_tmp[i];
                }
            } else {
                const float cs = shape.clamp_scale;
                for (int i = 0; i < 128; ++i) {
                    const float r = (u_tmp[i] > 0.0f) ? u_tmp[i] : 0.0f;
                    const float t = (cs > 0.0f) ? (cs * std::tanh(r / cs)) : r;
                    u_tmp[i] = t * t;
                }
            }

            const uint16_t* dn_suh = reinterpret_cast<const uint16_t*>(slab + layout.down_suh_off) + off;
            float* mh = scratch_mid_had_.data() + static_cast<size_t>(c) * static_cast<size_t>(I) + off;
            apply_had128(u_tmp, mh, dn_suh, nullptr, 128);
#if OPTC_EXL3_CPU_X86_64
            if (eff_mode == Exl3CpuKernelMode::AVX2_BITF32_NOSPILL) {
                pack_x_had_pairs(mh,
                                 scratch_mid_pairs_.data() + static_cast<size_t>(c) * x_pair_i_stride +
                                     static_cast<size_t>(blk) * 8u * 8u,
                                 128);
            } else if (eff_mode == Exl3CpuKernelMode::AVX2_F16C_NOSPILL) {
                pack_x_had_quads(mh,
                                 scratch_mid_packed_.data() + static_cast<size_t>(c) * static_cast<size_t>(i_tiles) * 32u +
                                     static_cast<size_t>(blk) * 8u * 32u,
                                 128);
            }
#endif
        };
        if (total_mid_b <= 12) {
            for (int idx = 0; idx < total_mid_b; ++idx) do_mid_blk(idx);
        } else {
            pool_.parallel_for_dynamic(total_mid_b, 2, [&](int beg, int end) noexcept {
                for (int idx = beg; idx < end; ++idx) do_mid_blk(idx);
            });
        }

        // Phase 3 + Fused Phase 4 when `num_cold * (H/128) >= num_threads_` (eliminates 1 full barrier!)
        const int h_blocks128 = H >> 7;
        const int total_out_b = num_cold * h_blocks128;
#if OPTC_EXL3_CPU_X86_64
        if ((eff_mode == Exl3CpuKernelMode::AVX2_BITF32_NOSPILL ||
             eff_mode == Exl3CpuKernelMode::AVX2_F16C_NOSPILL) &&
            total_out_b >= pool_.num_threads()) {
            pool_.parallel_for_dynamic(total_out_b, 1, [&](int beg, int end) noexcept {
                alignas(32) float z_tmp[128];
                alignas(32) float y_tmp[128];
                for (int idx = beg; idx < end; ++idx) {
                    const int c       = idx / h_blocks128;
                    const int blk     = idx - c * h_blocks128;
                    const int off     = blk << 7;
                    const int nt_base = blk << 3;
                    const uint8_t* slab = slab_ptrs[c];
                    const uint16_t* tr = reinterpret_cast<const uint16_t*>(slab + layout.down_trellis_off);
                    if (eff_mode == Exl3CpuKernelMode::AVX2_BITF32_NOSPILL) {
                        const double* mp = scratch_mid_pairs_.data() + static_cast<size_t>(c) * x_pair_i_stride;
                        for (int t = 0; t < 8; ++t) {
                            gemv_ntile_bitf32_nospill_avx2(tr, mp, z_tmp + t * 16, i_tiles, h_tiles, nt_base + t);
                        }
                    } else {
                        const float* mq = scratch_mid_packed_.data() + static_cast<size_t>(c) * static_cast<size_t>(i_tiles) * 32u;
                        for (int t = 0; t < 8; ++t) {
                            gemv_ntile_f16c_nospill_avx2(tr, mq, z_tmp + t * 16, i_tiles, h_tiles, nt_base + t);
                        }
                    }
                    const uint16_t* dn_svh = reinterpret_cast<const uint16_t*>(slab + layout.down_svh_off) + off;
                    apply_had128(z_tmp, y_tmp, nullptr, dn_svh, 128);
                    convert_f32_to_bf16(y_tmp, y_bf16_out + static_cast<size_t>(c) * static_cast<size_t>(H) + off, 128);
                }
            });
            return;
        }
#endif

        const int total_ht = num_cold * h_tiles;
        pool_.parallel_for_dynamic(total_ht, 2, [&](int beg, int end) noexcept {
            for (int idx = beg; idx < end; ++idx) {
                const int c  = idx / h_tiles;
                const int nt = idx - c * h_tiles;
                const uint8_t* slab = slab_ptrs[c];
                const uint16_t* tr = reinterpret_cast<const uint16_t*>(slab + layout.down_trellis_off);
                const float* mh = scratch_mid_had_.data() + static_cast<size_t>(c) * static_cast<size_t>(I);
                float* zd = scratch_z_down_.data() + static_cast<size_t>(c) * static_cast<size_t>(H) +
                            static_cast<size_t>(nt) * 16u;
#if OPTC_EXL3_CPU_X86_64
                if (eff_mode == Exl3CpuKernelMode::AVX2_BITF32_NOSPILL) {
                    const double* mp = scratch_mid_pairs_.data() + static_cast<size_t>(c) * x_pair_i_stride;
                    gemv_ntile_bitf32_nospill_avx2(tr, mp, zd, i_tiles, h_tiles, nt);
                } else if (eff_mode == Exl3CpuKernelMode::AVX2_F16C_NOSPILL) {
                    const float* mq = scratch_mid_packed_.data() + static_cast<size_t>(c) * static_cast<size_t>(i_tiles) * 32u;
                    gemv_ntile_f16c_nospill_avx2(tr, mq, zd, i_tiles, h_tiles, nt);
                } else
#endif
                if (eff_mode == Exl3CpuKernelMode::SCALAR_LUT64K_FMA) {
                    gemv_ntile_lut64k_scalar_fma(tr, mh, lut, zd, i_tiles, h_tiles, nt);
                } else {
                    gemv_ntile_scalar(tr, mh, zd, i_tiles, h_tiles, nt);
                }
            }
        });

        auto do_out_blk = [&](int idx) noexcept {
            alignas(32) float y_tmp[128];
            const int c   = idx / h_blocks128;
            const int blk = idx - c * h_blocks128;
            const int off = blk << 7;
            const uint8_t* slab = slab_ptrs[c];
            const uint16_t* dn_svh = reinterpret_cast<const uint16_t*>(slab + layout.down_svh_off) + off;
            const float* zd = scratch_z_down_.data() + static_cast<size_t>(c) * static_cast<size_t>(H) + off;
            apply_had128(zd, y_tmp, nullptr, dn_svh, 128);
            convert_f32_to_bf16(y_tmp, y_bf16_out + static_cast<size_t>(c) * static_cast<size_t>(H) + off, 128);
        };
        if (total_out_b <= 24) {
            for (int idx = 0; idx < total_out_b; ++idx) do_out_blk(idx);
        } else {
            pool_.parallel_for_dynamic(total_out_b, 2, [&](int beg, int end) noexcept {
                for (int idx = beg; idx < end; ++idx) do_out_blk(idx);
            });
        }
    }

private:
    static inline void convert_bf16_to_f32(const uint16_t* src, float* dst, int n) noexcept {
        int i = 0;
#if OPTC_EXL3_CPU_X86_64
        if (cpu_supports_avx2_fma()) {
            for (; i + 8 <= n; i += 8) {
                const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
                _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u32));
            }
        }
#endif
        for (; i < n; ++i) dst[i] = bf16_bits_to_f32(src[i]);
    }

    static inline void convert_f32_to_bf16(const float* src, uint16_t* dst, int n) noexcept {
        int i = 0;
#if OPTC_EXL3_CPU_X86_64
        if (cpu_supports_avx2_fma()) {
            const __m256i v_one  = _mm256_set1_epi32(1);
            const __m256i v_bias = _mm256_set1_epi32(0x7FFF);
            for (; i + 8 <= n; i += 8) {
                const __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(src + i));
                const __m256i lsb  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), v_one);
                const __m256i rnd  = _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(v_bias, lsb)), 16);
                const __m128i lo = _mm256_castsi256_si128(rnd);
                const __m128i hi = _mm256_extracti128_si256(rnd, 1);
                const __m128i p  = _mm_packus_epi32(lo, hi);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), p);
            }
        }
#endif
        for (; i < n; ++i) dst[i] = f32_to_bf16_bits(src[i]);
    }

    void ensure_scratch(int num_cold, int H, int I) {
        const size_t nc = static_cast<size_t>(num_cold);
        const size_t sz_x_f32  = static_cast<size_t>(H);
        const size_t sz_x_had  = 2u * nc * static_cast<size_t>(H);
        const size_t sz_x_pair = 2u * nc * static_cast<size_t>(H >> 4) * 8u;
        const size_t sz_x_pack = 2u * nc * static_cast<size_t>(H >> 4) * 32u;
        const size_t sz_z_i    = nc * static_cast<size_t>(I);
        const size_t sz_m_pair = nc * static_cast<size_t>(I >> 4) * 8u;
        const size_t sz_m_pack = nc * static_cast<size_t>(I >> 4) * 32u;
        const size_t sz_z_h    = nc * static_cast<size_t>(H);

        if (scratch_x_f32_.size() < sz_x_f32)       scratch_x_f32_.resize(sz_x_f32);
        if (scratch_x_had_.size() < sz_x_had)       scratch_x_had_.resize(sz_x_had);
        if (scratch_x_pairs_.size() < sz_x_pair)    scratch_x_pairs_.resize(sz_x_pair);
        if (scratch_x_packed_.size() < sz_x_pack)   scratch_x_packed_.resize(sz_x_pack);
        if (scratch_z_gate_.size() < sz_z_i)        scratch_z_gate_.resize(sz_z_i);
        if (scratch_z_up_.size() < sz_z_i)          scratch_z_up_.resize(sz_z_i);
        if (scratch_mid_had_.size() < sz_z_i)       scratch_mid_had_.resize(sz_z_i);
        if (scratch_mid_pairs_.size() < sz_m_pair)  scratch_mid_pairs_.resize(sz_m_pair);
        if (scratch_mid_packed_.size() < sz_m_pack) scratch_mid_packed_.resize(sz_m_pack);
        if (scratch_z_down_.size() < sz_z_h)        scratch_z_down_.resize(sz_z_h);
    }

    SpinBarrierWorkerPool pool_;
    bool                  use_avx2_ = false;
    bool                  use_f16c_ = false;

    std::vector<float>  scratch_x_f32_;
    std::vector<float>  scratch_x_had_;
    std::vector<double> scratch_x_pairs_;
    std::vector<float>  scratch_x_packed_;
    std::vector<float>  scratch_z_gate_;
    std::vector<float>  scratch_z_up_;
    std::vector<float>  scratch_mid_had_;
    std::vector<double> scratch_mid_pairs_;
    std::vector<float>  scratch_mid_packed_;
    std::vector<float>  scratch_z_down_;
};

// ============================================================================
// 4. Runtime Policy Gate (`OPTC_EXL3_CPU_COLD` & `OPTC_EXL3_CPU_COLD_MAX`)
// ============================================================================
enum class Exl3CpuColdPolicy : uint8_t {
    OFF      = 0, // =0 (default): strict 0-ULP GPU PCIe path (zero regression on PCIe 5.0 hosts with AVX2 bounce)
    AUTO     = 1, // auto: measured-win policy (pageable cold experts >= 1 MiB on CPU, pinned slabs on PCIe)
    FORCE_ON = 2, // =1: force CPU cold execution for up to max_experts on any valid EXL3_MCG shape
};

inline Exl3CpuColdPolicy parse_exl3_cpu_cold_policy() noexcept {
    const char* v = std::getenv("OPTC_EXL3_CPU_COLD");
    if (!v || !*v) return Exl3CpuColdPolicy::OFF;
    std::string s(v);
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return Exl3CpuColdPolicy::OFF;
    const size_t last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") return Exl3CpuColdPolicy::OFF;
    if (s == "1" || s == "true"  || s == "on"  || s == "yes" || s == "force" || s == "all") return Exl3CpuColdPolicy::FORCE_ON;
    if (s == "auto") return Exl3CpuColdPolicy::AUTO;
    return Exl3CpuColdPolicy::OFF;
}

inline int parse_exl3_cpu_cold_max(int default_max = 2) noexcept {
    const char* v = std::getenv("OPTC_EXL3_CPU_COLD_MAX");
    if (!v || !*v) return default_max;
    char* endp = nullptr;
    const long val = std::strtol(v, &endp, 10);
    if (endp == v || (endp && *endp != '\0') || val < 0) return default_max;
    return static_cast<int>((std::min)(val, 64L));
}

// Partition `cold_exps` into CPU-executed cold experts (already resident in Tier-1, pinned before
// returning!) and remaining PCIe cold experts, strictly tuned by Step 5c i9-14900K + RTX 5090
// roofline measurements:
//   - AUTO (`OPTC_EXL3_CPU_COLD=auto`, default):
//       Offloads PAGEABLE Tier-1 cold slabs (`>= 1 MiB`, ~350-700 us blocking PCIe bounce) to
//       simultaneous CPU-AVX2 (~200-280 us, 1.3x+ E2E win!) while keeping PINNED Tier-1 slabs
//       (~147 us async PCIe 5.0 DMA) on GPU for zero regression and 0-ULP on pinned-only layers.
//   - FORCE_ON (`OPTC_EXL3_CPU_COLD=1` / `on` / `force` / `all`):
//       Offloads pageable first, then pinned Tier-1 cold slabs up to `OPTC_EXL3_CPU_COLD_MAX`
//       (default 2) on any valid EXL3_MCG (`bits_x2=4`) shape (useful on PCIe 3.0/4.0 or tests).
//   - OFF (`OPTC_EXL3_CPU_COLD=0`): strict 0-ULP GPU PCIe rollback.
inline void partition_cold_for_cpu_t1(
    int                                      layer,
    const optc::tiered_moe::TieredMoeShape&  shape,
    const optc::tiered_moe::ExpertSlotLayout& layout,
    optc::tiered_moe::Tier1HostExpertStore&  tier1,
    std::vector<int>&                        cold_exps,
    std::vector<int>&                        out_cpu_exps,
    std::vector<int>&                        out_cpu_t1_slots,
    std::vector<const uint8_t*>&             out_cpu_slab_ptrs
) {
    out_cpu_exps.clear();
    out_cpu_t1_slots.clear();
    out_cpu_slab_ptrs.clear();
    if (cold_exps.empty() || !CpuAvx2Exl3McgExecutor::can_execute(shape) || !cpu_supports_avx2_fma()) {
        return;
    }
    const Exl3CpuColdPolicy pol = parse_exl3_cpu_cold_policy();
    if (pol == Exl3CpuColdPolicy::OFF) return;
    if (pol == Exl3CpuColdPolicy::AUTO && layout.slab_bytes < (1ULL << 20)) return;

    const bool has_explicit_max = (std::getenv("OPTC_EXL3_CPU_COLD_MAX") != nullptr &&
                                   *std::getenv("OPTC_EXL3_CPU_COLD_MAX") != '\0');
    const int user_max = parse_exl3_cpu_cold_max(2);
    if (user_max <= 0) return;

    const int n_total_cold = static_cast<int>(cold_exps.size());
    const int max_pageable = has_explicit_max ? user_max : (std::max)(user_max, 4);
    // In AUTO mode on PCIe 5.0 x8 (147 us pinned DMA vs ~200-280 us CPU-AVX2), only offload
    // pageable slabs by default; FORCE_ON (`=1`/`all`) also offloads pinned slabs up to `user_max`.
    const int max_pinned   = (pol == Exl3CpuColdPolicy::FORCE_ON) ? user_max : 0;

    std::vector<uint8_t> taken(static_cast<size_t>(n_total_cold), 0u);

    // Pass 1: Pageable Tier-1 cold experts first (beats ~350-700 us blocking pageable bounce!)
    for (int i = 0; i < n_total_cold && static_cast<int>(out_cpu_exps.size()) < max_pageable; ++i) {
        const int e = cold_exps[static_cast<size_t>(i)];
        const int s = tier1.find_slot(layer, e);
        if (s >= 0 && !tier1.is_slot_cuda_pinned(s)) {
            if (tier1.pin_slot(s)) {
                taken[static_cast<size_t>(i)] = 1u;
                out_cpu_exps.push_back(e);
                out_cpu_t1_slots.push_back(s);
                out_cpu_slab_ptrs.push_back(tier1.slot_ptr(s));
            }
        }
    }

    // Pass 2: Pinned Tier-1 cold experts (when FORCE_ON / `=1` / `all`)
    for (int i = 0; i < n_total_cold && static_cast<int>(out_cpu_exps.size()) < max_pinned; ++i) {
        if (taken[static_cast<size_t>(i)]) continue;
        const int e = cold_exps[static_cast<size_t>(i)];
        const int s = tier1.find_slot(layer, e);
        if (s >= 0 && tier1.is_slot_cuda_pinned(s)) {
            if (tier1.pin_slot(s)) {
                taken[static_cast<size_t>(i)] = 1u;
                out_cpu_exps.push_back(e);
                out_cpu_t1_slots.push_back(s);
                out_cpu_slab_ptrs.push_back(tier1.slot_ptr(s));
            }
        }
    }

    if (!out_cpu_exps.empty()) {
        int write_pos = 0;
        for (int i = 0; i < n_total_cold; ++i) {
            if (!taken[static_cast<size_t>(i)]) {
                cold_exps[static_cast<size_t>(write_pos++)] = cold_exps[static_cast<size_t>(i)];
            }
        }
        cold_exps.resize(static_cast<size_t>(write_pos));
    }
}

} // namespace optc::exl3_cpu
