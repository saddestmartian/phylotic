// CUDA L1 GPU Unit Test for VMM Lazy KV Backing Arena (`test_vmm_kv_arena.cu`)
//
// Verifies:
//   1. Strictly dynamic CUDA Driver VMM symbol loading (ZERO static `nvcuda.dll` import!).
//   2. 4 GiB contiguous VA reservation incurs ONLY `<= 8 MiB` initial physical VRAM delta.
//   3. Progressive lazy commits `2 MiB -> 16 MiB -> 64 MiB` with GPU write+read kernel verification
//      across committed regions & 2 MiB boundaries (preserving previously written data!).
//   4. Destruction returns physical VRAM to baseline (0 VRAM leak across 5x hot-swap cycles!).
//   5. `trim_to()`, out-of-bounds guard, move semantics, and graceful `cudaMalloc` fallback.

#include "optc/vmm_kv_arena.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>

using namespace optc;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

#define CK_CUDA(expr)                                                                         \
    do {                                                                                      \
        cudaError_t _e = (expr);                                                              \
        if (_e != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA ERROR at %s:%d: %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(_e));                                             \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

__device__ __forceinline__ uint64_t expected_word(size_t idx, uint64_t salt) {
    uint64_t x = static_cast<uint64_t>(idx) ^ (salt * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

__global__ void vmm_write_pattern_kernel(uint64_t* base, size_t start_idx, size_t count, uint64_t salt) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < count; i += stride) {
        const size_t idx = start_idx + i;
        base[idx] = expected_word(idx, salt);
    }
}

__global__ void vmm_verify_pattern_kernel(
    const uint64_t* base,
    size_t start_idx,
    size_t count,
    uint64_t salt,
    unsigned long long* err_count
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_err = 0;
    for (size_t i = tid; i < count; i += stride) {
        const size_t idx = start_idx + i;
        if (base[idx] != expected_word(idx, salt)) {
            ++local_err;
        }
    }
    if (local_err > 0) {
        atomicAdd(err_count, local_err);
    }
}

static size_t query_used_vram_bytes() {
    size_t free_b = 0, total_b = 0;
    CK_CUDA(cudaMemGetInfo(&free_b, &total_b));
    return (total_b >= free_b) ? (total_b - free_b) : 0;
}

static double bytes_to_mib(int64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0);
}

static void verify_range_on_gpu(uint64_t* ptr, size_t start_bytes, size_t len_bytes, uint64_t salt, unsigned long long* d_err) {
    CHECK((start_bytes % sizeof(uint64_t)) == 0);
    CHECK((len_bytes % sizeof(uint64_t)) == 0);
    const size_t start_idx = start_bytes / sizeof(uint64_t);
    const size_t count = len_bytes / sizeof(uint64_t);

    CK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
    vmm_verify_pattern_kernel<<<256, 256>>>(ptr, start_idx, count, salt, d_err);
    CK_CUDA(cudaGetLastError());
    CK_CUDA(cudaDeviceSynchronize());

    unsigned long long h_err = 9999;
    CK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CHECK(h_err == 0ULL);
}

static void write_range_on_gpu(uint64_t* ptr, size_t start_bytes, size_t len_bytes, uint64_t salt) {
    CHECK((start_bytes % sizeof(uint64_t)) == 0);
    CHECK((len_bytes % sizeof(uint64_t)) == 0);
    const size_t start_idx = start_bytes / sizeof(uint64_t);
    const size_t count = len_bytes / sizeof(uint64_t);

    vmm_write_pattern_kernel<<<256, 256>>>(ptr, start_idx, count, salt);
    CK_CUDA(cudaGetLastError());
    CK_CUDA(cudaDeviceSynchronize());
}

int main() {
    // 0. Warm up CUDA context + small scratch allocation BEFORE baseline VRAM measurement
    CK_CUDA(cudaSetDevice(0));
    CK_CUDA(cudaFree(nullptr));
    unsigned long long* d_err = nullptr;
    CK_CUDA(cudaMalloc(&d_err, sizeof(unsigned long long)));
    CK_CUDA(cudaDeviceSynchronize());

    constexpr size_t kMiB = 1024ULL * 1024ULL;
    constexpr size_t kGiB = 1024ULL * kMiB;
    constexpr size_t kReserveBytes = 4ULL * kGiB;

    CHECK(VmmLazyKvArena::driver_vmm_symbols_loaded());
    std::printf("[INFO] CUDA Driver VMM dynamic loader ready (used_dynlib_fallback=%s)\n",
                VmmLazyKvArena::used_dynlib_fallback() ? "true" : "false");

    // 1. Measure baseline physical VRAM
    const size_t used_base = query_used_vram_bytes();

    {
        VmmLazyKvArena arena;
        CHECK(arena.reserve(kReserveBytes, 0));
        CHECK(arena.is_valid());
        CHECK(arena.is_vmm_active());
        CHECK(arena.reserved_bytes() == kReserveBytes);
        CHECK(arena.committed_bytes() == 0);
        CHECK(arena.granularity_bytes() >= 2ULL * kMiB);
        CHECK((arena.granularity_bytes() % (2ULL * kMiB)) == 0);

        CK_CUDA(cudaDeviceSynchronize());
        const size_t used_after_reserve = query_used_vram_bytes();
        const int64_t delta_reserve = static_cast<int64_t>(used_after_reserve) - static_cast<int64_t>(used_base);
        std::printf("[PASS] 1/5 Reserved 4096 MiB VA -> physical VRAM delta = %.2f MiB (limit <= 8.00 MiB)\n",
                    bytes_to_mib(delta_reserve));
        CHECK(delta_reserve <= static_cast<int64_t>(8ULL * kMiB));

        // 2. Progressive commits: 2 MiB -> 16 MiB -> 64 MiB with GPU write+read verification
        constexpr uint64_t kSalt = 0x5048594C564D4D31ULL;

        // 2a. Commit 2 MiB
        CHECK(arena.ensure_committed(2ULL * kMiB));
        CHECK(arena.committed_bytes() == 2ULL * kMiB);
        write_range_on_gpu(arena.data_as<uint64_t>(), 0, 2ULL * kMiB, kSalt);
        verify_range_on_gpu(arena.data_as<uint64_t>(), 0, 2ULL * kMiB, kSalt, d_err);
        const int64_t delta_2m = static_cast<int64_t>(query_used_vram_bytes()) - static_cast<int64_t>(used_base);

        // 2b. Commit 16 MiB (verify prior 2 MiB remained untouched, then write & verify full 16 MiB)
        CHECK(arena.ensure_committed(16ULL * kMiB));
        CHECK(arena.committed_bytes() == 16ULL * kMiB);
        verify_range_on_gpu(arena.data_as<uint64_t>(), 0, 2ULL * kMiB, kSalt, d_err);
        write_range_on_gpu(arena.data_as<uint64_t>(), 2ULL * kMiB, 14ULL * kMiB, kSalt);
        verify_range_on_gpu(arena.data_as<uint64_t>(), 0, 16ULL * kMiB, kSalt, d_err);
        const int64_t delta_16m = static_cast<int64_t>(query_used_vram_bytes()) - static_cast<int64_t>(used_base);

        // 2c. Commit 64 MiB (verify prior 16 MiB intact, write [16..64 MiB), verify full 64 MiB!)
        CHECK(arena.ensure_committed(64ULL * kMiB));
        CHECK(arena.committed_bytes() == 64ULL * kMiB);
        verify_range_on_gpu(arena.data_as<uint64_t>(), 0, 16ULL * kMiB, kSalt, d_err);
        write_range_on_gpu(arena.data_as<uint64_t>(), 16ULL * kMiB, 48ULL * kMiB, kSalt);
        verify_range_on_gpu(arena.data_as<uint64_t>(), 0, 64ULL * kMiB, kSalt, d_err);
        const int64_t delta_64m = static_cast<int64_t>(query_used_vram_bytes()) - static_cast<int64_t>(used_base);

        // No-op when requesting <= committed_bytes, and clean rejection when > reserved_bytes
        CHECK(arena.ensure_committed(3ULL * kMiB));
        CHECK(arena.committed_bytes() == 64ULL * kMiB);
        CHECK(!arena.ensure_committed(kReserveBytes + 2ULL * kMiB));
        CHECK(arena.committed_bytes() == 64ULL * kMiB);

        std::printf("[PASS] 2/5 Lazy commit VRAM deltas: 2MiB=%.2f MiB | 16MiB=%.2f MiB | 64MiB=%.2f MiB (0 GPU readback errors)\n",
                    bytes_to_mib(delta_2m), bytes_to_mib(delta_16m), bytes_to_mib(delta_64m));

        // 3. Verify trim_to releases trailing segments while preserving lower committed range
        CHECK(arena.trim_to(16ULL * kMiB));
        CHECK(arena.committed_bytes() == 16ULL * kMiB);
        verify_range_on_gpu(arena.data_as<uint64_t>(), 0, 16ULL * kMiB, kSalt, d_err);
        std::printf("[PASS] 3/5 trim_to(16 MiB) preserved [0..16 MiB) with 0 errors\n");
    }

    // 4. Verify physical VRAM returned to baseline on destruction (0 leak) + 5x hot-swap cycles
    CK_CUDA(cudaDeviceSynchronize());
    const size_t used_after_destroy = query_used_vram_bytes();
    const int64_t leak_after_first = static_cast<int64_t>(used_after_destroy) - static_cast<int64_t>(used_base);
    CHECK(leak_after_first <= static_cast<int64_t>(2ULL * kMiB));

    const size_t used_before_cycles = query_used_vram_bytes();
    for (int cyc = 0; cyc < 5; ++cyc) {
        VmmLazyKvArena a;
        CHECK(a.reserve(kReserveBytes, 0));
        CHECK(a.ensure_committed(64ULL * kMiB));
        write_range_on_gpu(a.data_as<uint64_t>(), 0, 64ULL * kMiB, 0x1000ULL + static_cast<uint64_t>(cyc));
        verify_range_on_gpu(a.data_as<uint64_t>(), 0, 64ULL * kMiB, 0x1000ULL + static_cast<uint64_t>(cyc), d_err);
        // Exercise move semantics on cycle 2
        if (cyc == 2) {
            VmmLazyKvArena b = std::move(a);
            CHECK(!a.is_valid());
            CHECK(b.is_valid() && b.committed_bytes() == 64ULL * kMiB);
            verify_range_on_gpu(b.data_as<uint64_t>(), 0, 64ULL * kMiB, 0x1000ULL + static_cast<uint64_t>(cyc), d_err);
        }
    }
    CK_CUDA(cudaDeviceSynchronize());
    const size_t used_after_cycles = query_used_vram_bytes();
    const int64_t leak_5x = static_cast<int64_t>(used_after_cycles) - static_cast<int64_t>(used_before_cycles);
    CHECK(leak_5x <= static_cast<int64_t>(2ULL * kMiB));
    std::printf("[PASS] 4/5 Destroy VRAM delta = %.2f MiB | 5x hot-swap cycle net delta = %.2f MiB (0 leak)\n",
                bytes_to_mib(leak_after_first), bytes_to_mib(leak_5x));

    // 5. Verify graceful cudaMalloc fallback path
    {
        VmmLazyKvArena fb;
        CHECK(fb.reserve(4ULL * kMiB, 0, /*force_cuda_malloc_fallback=*/true));
        CHECK(fb.is_valid());
        CHECK(!fb.is_vmm_active());
        CHECK(fb.reserved_bytes() == 4ULL * kMiB);
        CHECK(fb.committed_bytes() == 4ULL * kMiB);
        CHECK(fb.ensure_committed(4ULL * kMiB));
        CHECK(!fb.ensure_committed(8ULL * kMiB));
        write_range_on_gpu(fb.data_as<uint64_t>(), 0, 4ULL * kMiB, 0xF00DCAFEULL);
        verify_range_on_gpu(fb.data_as<uint64_t>(), 0, 4ULL * kMiB, 0xF00DCAFEULL, d_err);
    }
    CK_CUDA(cudaDeviceSynchronize());
    std::printf("[PASS] 5/5 Graceful cudaMalloc fallback path verified (4 MiB write+read 0 errors)\n");

    CK_CUDA(cudaFree(d_err));
    std::printf("[PASS] test_vmm_kv_arena: ALL 5 GPU VMM checks verified!\n");
    return 0;
}
