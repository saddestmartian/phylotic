// Track D5 L1 CUDA Kernel Unit Test & Microbenchmark (`test_d5_gpu_top_logprobs.cu`)
// Verifies `kernels/gpu_top_logprobs.cuh` on GPU against exact FP64 CPU reference:
//   1. Realistic peaked softmax at V=248,320 (B=1 & B=32, top_k=0/1/5/8/20)
//   2. Overflow/underflow shift stability (+1000.0f and -1000.0f)
//   3. NaN / +Inf / -Inf resilience + all-non-finite row graceful handling
//   4. Adversarial uniform/flat distribution (cand_cnt > 512 -> exact fallback tie-breaking)
//   5. Sparse single-spike distribution (cand_cnt == 1 < k -> exact fallback)
//   6. Candidate-buffer boundary (cand_cnt == 512 fast path vs cand_cnt == 513 fallback) + ties
//   7. Small vocab (V=8 < k=20), non-multiple-of-4 vocab (V=1003), unaligned row_stride (1005)
//   8. Indirect row gather (`d_row_indices`) + per-row `d_top_ks` with `< 0` skip sentinel
//   9. Out-of-range / non-top `chosen_id` handling
//  10. FP16 (`__half`) overload parity
//  11. Microbenchmark: V=248,320, B=1 and B=32, top_k=8 and top_k=20 (us/row)

#include "gpu_top_logprobs.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

static_assert(std::is_trivially_copyable_v<optc::GpuTokenLogprobPod>,
              "GpuTokenLogprobPod must be trivially copyable");
static_assert(sizeof(optc::GpuTokenLogprobPod) == 176, "GpuTokenLogprobPod must be 176 bytes");
static_assert(alignof(optc::GpuTokenLogprobPod) == 16, "GpuTokenLogprobPod must be 16-byte aligned");

#define CUDA_CK(expr)                                                                            \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA ERROR at %s:%d: %s (%s)\n",                               \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_e));                     \
            std::abort();                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            std::abort();                                                                        \
        }                                                                                        \
    } while (0)

namespace {

optc::GpuTokenLogprobPod cpu_ref_top_logprobs(
    const float* row,
    int vocab_size,
    int32_t chosen_id,
    int top_k)
{
    optc::GpuTokenLogprobPod out;
    out.chosen_id      = chosen_id;
    out.chosen_logprob = -100.0f;
    out.top_k          = 0;
    out._pad           = 0;
    for (int j = 0; j < 20; ++j) {
        out.top_ids[j]      = -1;
        out.top_logprobs[j] = -100.0f;
    }
    if (!row || vocab_size <= 0) return out;

    const int k = (std::max)(0, (std::min)(top_k, 20));
    float max_logit = -std::numeric_limits<float>::infinity();
    struct Pair { float v; int32_t id; };
    std::vector<Pair> top;
    top.reserve(static_cast<size_t>(k) + 1);

    for (int i = 0; i < vocab_size; ++i) {
        const float v = row[i];
        if (!std::isfinite(v)) continue;
        if (v > max_logit) max_logit = v;
    }
    if (!std::isfinite(max_logit)) return out;

    double sum_exp = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        const float v = row[i];
        if (!std::isfinite(v)) continue;
        const double d = static_cast<double>(v) - static_cast<double>(max_logit);
        if (d > -80.0) sum_exp += std::exp(d);
    }
    const double lse = static_cast<double>(max_logit) + std::log((sum_exp > 0.0) ? sum_exp : 1.0);

    if (chosen_id >= 0 && chosen_id < vocab_size && std::isfinite(row[chosen_id])) {
        out.chosen_logprob = static_cast<float>(static_cast<double>(row[chosen_id]) - lse);
    }

    if (k > 0) {
        std::vector<Pair> finite_items;
        finite_items.reserve(static_cast<size_t>(vocab_size));
        for (int i = 0; i < vocab_size; ++i) {
            if (std::isfinite(row[i])) {
                finite_items.push_back(Pair{row[i], static_cast<int32_t>(i)});
            }
        }
        const int take = (std::min)(k, static_cast<int>(finite_items.size()));
        auto cmp = [](const Pair& a, const Pair& b) {
            if (a.v != b.v) return a.v > b.v;
            return a.id < b.id;
        };
        if (take > 0) {
            std::partial_sort(finite_items.begin(), finite_items.begin() + take, finite_items.end(), cmp);
            out.top_k = take;
            for (int j = 0; j < take; ++j) {
                out.top_ids[j]      = finite_items[static_cast<size_t>(j)].id;
                out.top_logprobs[j] = static_cast<float>(
                    static_cast<double>(finite_items[static_cast<size_t>(j)].v) - lse);
            }
        }
    }
    return out;
}

static float g_max_abs_err = 0.0f;

void verify_pod_close(
    const optc::GpuTokenLogprobPod& got,
    const optc::GpuTokenLogprobPod& ref,
    const char* label,
    float tol = 1e-5f)
{
    const float chosen_err = std::fabs(got.chosen_logprob - ref.chosen_logprob);
    if (chosen_err > g_max_abs_err) g_max_abs_err = chosen_err;
    if (got.chosen_id != ref.chosen_id ||
        got.top_k != ref.top_k ||
        chosen_err > tol) {
        std::fprintf(stderr,
            "MISMATCH [%s]: chosen_id got=%d ref=%d | chosen_lp got=%.7f ref=%.7f | top_k got=%d ref=%d\n",
            label, got.chosen_id, ref.chosen_id, got.chosen_logprob, ref.chosen_logprob, got.top_k, ref.top_k);
        std::abort();
    }
    for (int j = 0; j < ref.top_k; ++j) {
        const float top_err = std::fabs(got.top_logprobs[j] - ref.top_logprobs[j]);
        if (top_err > g_max_abs_err) g_max_abs_err = top_err;
        if (got.top_ids[j] != ref.top_ids[j] || top_err > tol) {
            std::fprintf(stderr,
                "MISMATCH [%s] top[%d]: id got=%d ref=%d | lp got=%.7f ref=%.7f\n",
                label, j, got.top_ids[j], ref.top_ids[j], got.top_logprobs[j], ref.top_logprobs[j]);
            std::abort();
        }
        if (j > 0) {
            CHECK(got.top_logprobs[j - 1] >= got.top_logprobs[j]);
        }
    }
    for (int j = ref.top_k; j < 20; ++j) {
        CHECK(got.top_ids[j] == -1);
        CHECK(got.top_logprobs[j] == -100.0f);
    }
}

void run_gpu_and_verify(
    const std::vector<float>& h_logits,
    int n_src_rows,
    int vocab_size,
    size_t row_stride,
    const std::vector<int32_t>& h_row_indices, // empty -> nullptr
    const std::vector<int32_t>& h_chosen_ids,
    const std::vector<int32_t>& h_top_ks,      // empty -> nullptr
    int uniform_top_k,
    const char* label,
    float tol = 1e-5f)
{
    const int n_rows = static_cast<int>(h_chosen_ids.size());
    float* d_logits = nullptr;
    int32_t* d_row_indices = nullptr;
    int32_t* d_chosen_ids = nullptr;
    int32_t* d_top_ks = nullptr;
    optc::GpuTokenLogprobPod* d_out = nullptr;

    CUDA_CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (!h_row_indices.empty()) {
        CUDA_CK(cudaMalloc(&d_row_indices, h_row_indices.size() * sizeof(int32_t)));
        CUDA_CK(cudaMemcpy(d_row_indices, h_row_indices.data(), h_row_indices.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    CUDA_CK(cudaMalloc(&d_chosen_ids, h_chosen_ids.size() * sizeof(int32_t)));
    CUDA_CK(cudaMemcpy(d_chosen_ids, h_chosen_ids.data(), h_chosen_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (!h_top_ks.empty()) {
        CUDA_CK(cudaMalloc(&d_top_ks, h_top_ks.size() * sizeof(int32_t)));
        CUDA_CK(cudaMemcpy(d_top_ks, h_top_ks.data(), h_top_ks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    // Pre-fill d_out with sentinel pattern to verify `< 0` skipped rows are untouched.
    std::vector<optc::GpuTokenLogprobPod> h_out(static_cast<size_t>(n_rows));
    for (int r = 0; r < n_rows; ++r) {
        h_out[static_cast<size_t>(r)].chosen_id      = 777000 + r;
        h_out[static_cast<size_t>(r)].chosen_logprob = -42.5f;
        h_out[static_cast<size_t>(r)].top_k          = 13;
        h_out[static_cast<size_t>(r)].top_ids[0]     = 999;
    }
    CUDA_CK(cudaMalloc(&d_out, static_cast<size_t>(n_rows) * sizeof(optc::GpuTokenLogprobPod)));
    CUDA_CK(cudaMemcpy(d_out, h_out.data(), static_cast<size_t>(n_rows) * sizeof(optc::GpuTokenLogprobPod), cudaMemcpyHostToDevice));

    optc::kernels::launch_gpu_top_logprobs(
        d_logits, d_row_indices, d_chosen_ids, d_top_ks, d_out,
        n_rows, vocab_size, row_stride, uniform_top_k, nullptr);
    CUDA_CK(cudaGetLastError());
    CUDA_CK(cudaDeviceSynchronize());

    CUDA_CK(cudaMemcpy(h_out.data(), d_out, static_cast<size_t>(n_rows) * sizeof(optc::GpuTokenLogprobPod), cudaMemcpyDeviceToHost));

    for (int r = 0; r < n_rows; ++r) {
        const int eff_k = h_top_ks.empty() ? uniform_top_k : h_top_ks[static_cast<size_t>(r)];
        if (eff_k < 0) {
            CHECK(h_out[static_cast<size_t>(r)].chosen_id == 777000 + r);
            CHECK(h_out[static_cast<size_t>(r)].chosen_logprob == -42.5f);
            CHECK(h_out[static_cast<size_t>(r)].top_k == 13);
            CHECK(h_out[static_cast<size_t>(r)].top_ids[0] == 999);
            continue;
        }
        const int src_row = h_row_indices.empty() ? r : h_row_indices[static_cast<size_t>(r)];
        CHECK(src_row >= 0 && src_row < n_src_rows);
        const float* row_ptr = h_logits.data() + static_cast<size_t>(src_row) * row_stride;
        const optc::GpuTokenLogprobPod ref = cpu_ref_top_logprobs(
            row_ptr, vocab_size, h_chosen_ids[static_cast<size_t>(r)], eff_k);
        verify_pod_close(h_out[static_cast<size_t>(r)], ref, label, tol);
    }

    CUDA_CK(cudaFree(d_out));
    if (d_top_ks) CUDA_CK(cudaFree(d_top_ks));
    CUDA_CK(cudaFree(d_chosen_ids));
    if (d_row_indices) CUDA_CK(cudaFree(d_row_indices));
    CUDA_CK(cudaFree(d_logits));
}

void test_realistic_vocab_and_modes() {
    constexpr int V = 248320;
    std::mt19937 rng(20261226u);
    std::normal_distribution<float> base_dist(-20.0f, 3.0f);
    std::uniform_int_distribution<int> tok_dist(0, V - 1);

    // 4 realistic peaked rows at V = 248,320
    constexpr int B = 4;
    std::vector<float> logits(static_cast<size_t>(B) * V);
    std::vector<int32_t> chosen(B);
    for (int r = 0; r < B; ++r) {
        float* row = logits.data() + static_cast<size_t>(r) * V;
        for (int i = 0; i < V; ++i) row[i] = base_dist(rng);
        // Inject ~25 realistic near-top logits within [0..10] of peak
        const float peak = 18.0f + static_cast<float>(r) * 3.5f;
        for (int s = 0; s < 25; ++s) {
            const int id = tok_dist(rng);
            row[id] = peak - static_cast<float>(s) * 0.35f;
        }
        // Choose a non-top token on row 1, top token on others
        chosen[r] = (r == 1) ? 12345 : tok_dist(rng);
    }

    for (int k : {0, 1, 5, 8, 20, 42}) {
        run_gpu_and_verify(logits, B, V, V, {}, chosen, {}, k, "realistic_248k");
    }
    std::printf("[PASS] Realistic V=248,320 B=4 peaked softmax (top_k=0/1/5/8/20/clamp42)\n");
}

void test_edge_cases_and_adversarial() {
    // 1. Shift stability (+1000 / -1000), NaN, +Inf, -Inf, ties, all-non-finite
    {
        constexpr int V = 1024;
        std::vector<float> logits(4 * V, -50.0f);
        // Row 0: +1000 shift + ties + NaN/+Inf/-Inf
        float* r0 = logits.data();
        for (int i = 0; i < V; ++i) r0[i] = 990.0f + static_cast<float>(i % 7);
        r0[10] = 1002.0f;
        r0[20] = 1002.0f; // tie with 10
        r0[30] = 1002.0f; // tie with 10, 20
        r0[40] = std::numeric_limits<float>::quiet_NaN();
        r0[41] = std::numeric_limits<float>::infinity();
        r0[42] = -std::numeric_limits<float>::infinity();
        r0[50] = 1001.5f;

        // Row 1: -1000 shift
        float* r1 = logits.data() + V;
        for (int i = 0; i < V; ++i) r1[i] = -1020.0f + static_cast<float>(i % 13) * 0.5f;
        r1[77] = -999.0f;

        // Row 2: ALL non-finite (NaN / +Inf / -Inf)
        float* r2 = logits.data() + 2 * V;
        for (int i = 0; i < V; ++i) {
            if (i % 3 == 0) r2[i] = std::numeric_limits<float>::quiet_NaN();
            else if (i % 3 == 1) r2[i] = std::numeric_limits<float>::infinity();
            else r2[i] = -std::numeric_limits<float>::infinity();
        }

        // Row 3: Single spike (cand_cnt == 1 < k -> forces exact fallback!)
        float* r3 = logits.data() + 3 * V;
        for (int i = 0; i < V; ++i) r3[i] = -100.0f - static_cast<float>(i) * 0.01f;
        r3[513] = 50.0f;

        std::vector<int32_t> chosen = {40, 77, 0, 513}; // row 0 chosen is NaN -> -100.0f!
        run_gpu_and_verify(logits, 4, V, V, {}, chosen, {}, 20, "shift_nan_inf_spike");

        // Also test out-of-range chosen_id (-1 and V)
        std::vector<int32_t> bad_chosen = {-1, V, -5, V + 99};
        run_gpu_and_verify(logits, 4, V, V, {}, bad_chosen, {}, 8, "oob_chosen_id");
        std::printf("[PASS] +1000/-1000 shift, NaN/+Inf/-Inf, all-non-finite, single-spike fallback, OOB chosen_id\n");
    }

    // 2. Adversarial flat/uniform distribution at full V=248,320 (cand_cnt > 512 -> exact fallback tie-breaking)
    {
        constexpr int V = 248320;
        std::vector<float> flat(V, 1.25f);
        run_gpu_and_verify(flat, 1, V, V, {}, {123456}, {}, 20, "flat_uniform_248k");
        std::printf("[PASS] Flat/uniform V=248,320 exact fallback tie-breaking (top_ids=0..19)\n");
    }

    // 3. Candidate buffer boundary: cand_cnt == 512 (fast path) vs cand_cnt == 513 (fallback path)
    {
        constexpr int V = 4096;
        std::vector<float> logits(2 * V, -50.0f);
        // Row 0: exactly 512 candidates within 12.0 of max
        for (int i = 0; i < 512; ++i) {
            logits[static_cast<size_t>(i * 7 + 3)] = 10.0f - static_cast<float>(i % 16) * 0.25f;
        }
        // Row 1: exactly 513 candidates within 12.0 of max
        for (int i = 0; i < 513; ++i) {
            logits[static_cast<size_t>(V + i * 7 + 2)] = 10.0f - static_cast<float>(i % 16) * 0.25f;
        }
        run_gpu_and_verify(logits, 2, V, V, {}, {3, 2}, {}, 20, "cand_512_vs_513");
        std::printf("[PASS] Candidate buffer boundary (cand_cnt=512 fast path vs cand_cnt=513 fallback)\n");
    }

    // 4. Small vocab (V=8 < k=20), non-multiple-of-4 vocab (V=1003), unaligned row_stride (1005)
    {
        std::vector<float> small_v = {1.0f, 3.0f, 3.0f, -2.0f, std::numeric_limits<float>::quiet_NaN(), 2.5f, 0.0f, -1.0f};
        run_gpu_and_verify(small_v, 1, 8, 8, {}, {0}, {}, 20, "small_vocab_8");

        constexpr int V = 1003;
        constexpr size_t stride = 1005; // intentionally not a multiple of 4 (tests scalar path!)
        std::vector<float> unaligned(3 * stride, -30.0f);
        for (int r = 0; r < 3; ++r) {
            for (int i = 0; i < V; ++i) {
                unaligned[static_cast<size_t>(r) * stride + static_cast<size_t>(i)] =
                    std::sin(static_cast<float>(i * (r + 1))) * 5.0f;
            }
            // Put huge sentinel in padding columns [V..stride) to prove they are NEVER read!
            for (size_t i = V; i < stride; ++i) {
                unaligned[static_cast<size_t>(r) * stride + i] = 1e6f;
            }
        }
        run_gpu_and_verify(unaligned, 3, V, stride, {}, {1002, 0, 501}, {}, 12, "unaligned_stride_1005");
        std::printf("[PASS] Small vocab (V=8 < k=20), non-mult4 (V=1003), unaligned row_stride=1005\n");
    }

    // 5. Indirect row gather (`d_row_indices`) + per-row `d_top_ks` with `< 0` skip sentinel
    {
        constexpr int V = 2048;
        constexpr int n_src = 8;
        std::mt19937 rng(42u);
        std::normal_distribution<float> dist(0.0f, 4.0f);
        std::vector<float> logits(static_cast<size_t>(n_src) * V);
        for (float& x : logits) x = dist(rng);

        // Tree-verify style gather: select rows {5, 2, 7, 0, 3}, skip outputs 1 and 3!
        std::vector<int32_t> row_idx = {5, 2, 7, 0, 3};
        std::vector<int32_t> chosen  = {10, 20, 30, 40, 50};
        std::vector<int32_t> top_ks  = {8, -1, 20, -1, 0};
        run_gpu_and_verify(logits, n_src, V, V, row_idx, chosen, top_ks, 99, "gather_and_skip");
        std::printf("[PASS] Indirect row gather (`d_row_indices`) + per-row `d_top_ks` (<0 skip sentinel)\n");
    }

    // 6. FP16 (`__half`) overload parity
    {
        constexpr int V = 4096;
        std::mt19937 rng(99u);
        std::normal_distribution<float> dist(-4.0f, 2.5f);
        std::vector<__half> h_fp16(static_cast<size_t>(2) * V);
        std::vector<float>  h_f32_ref(static_cast<size_t>(2) * V);
        for (size_t i = 0; i < h_fp16.size(); ++i) {
            h_fp16[i]    = __float2half(dist(rng));
            h_f32_ref[i] = __half2float(h_fp16[i]);
        }
        std::vector<int32_t> chosen = {17, 2049};
        __half* d_logits = nullptr;
        int32_t* d_chosen = nullptr;
        optc::GpuTokenLogprobPod* d_out = nullptr;
        CUDA_CK(cudaMalloc(&d_logits, h_fp16.size() * sizeof(__half)));
        CUDA_CK(cudaMemcpy(d_logits, h_fp16.data(), h_fp16.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CK(cudaMalloc(&d_chosen, chosen.size() * sizeof(int32_t)));
        CUDA_CK(cudaMemcpy(d_chosen, chosen.data(), chosen.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CK(cudaMalloc(&d_out, 2 * sizeof(optc::GpuTokenLogprobPod)));
        optc::kernels::launch_gpu_top_logprobs(d_logits, nullptr, d_chosen, nullptr, d_out, 2, V, V, 10, nullptr);
        CUDA_CK(cudaGetLastError());
        CUDA_CK(cudaDeviceSynchronize());
        std::vector<optc::GpuTokenLogprobPod> got(2);
        CUDA_CK(cudaMemcpy(got.data(), d_out, 2 * sizeof(optc::GpuTokenLogprobPod), cudaMemcpyDeviceToHost));
        for (int r = 0; r < 2; ++r) {
            const auto ref = cpu_ref_top_logprobs(h_f32_ref.data() + static_cast<size_t>(r) * V, V, chosen[r], 10);
            verify_pod_close(got[static_cast<size_t>(r)], ref, "fp16_overload");
        }
        CUDA_CK(cudaFree(d_out));
        CUDA_CK(cudaFree(d_chosen));
        CUDA_CK(cudaFree(d_logits));
        std::printf("[PASS] FP16 (__half) overload parity\n");
    }
}

void run_microbenchmark(bool bench_mode) {
    constexpr int V = 248320;
    constexpr int max_B = 32;
    std::mt19937 rng(7u);
    std::normal_distribution<float> dist(-18.0f, 3.0f);
    std::vector<float> h_logits(static_cast<size_t>(max_B) * V);
    for (int r = 0; r < max_B; ++r) {
        float* row = h_logits.data() + static_cast<size_t>(r) * V;
        for (int i = 0; i < V; ++i) row[i] = dist(rng);
        for (int s = 0; s < 30; ++s) row[(r * 997 + s * 131) % V] = 16.0f - static_cast<float>(s) * 0.3f;
    }
    std::vector<int32_t> h_chosen(max_B, 0);

    float* d_logits = nullptr;
    int32_t* d_chosen = nullptr;
    optc::GpuTokenLogprobPod* d_out = nullptr;
    CUDA_CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMalloc(&d_chosen, max_B * sizeof(int32_t)));
    CUDA_CK(cudaMemcpy(d_chosen, h_chosen.data(), max_B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMalloc(&d_out, max_B * sizeof(optc::GpuTokenLogprobPod)));

    // Verify B=32 parity on row 0 and row 31 once
    optc::kernels::launch_gpu_top_logprobs(d_logits, nullptr, d_chosen, nullptr, d_out, max_B, V, V, 20, nullptr);
    CUDA_CK(cudaGetLastError());
    CUDA_CK(cudaDeviceSynchronize());
    std::vector<optc::GpuTokenLogprobPod> h_out(max_B);
    CUDA_CK(cudaMemcpy(h_out.data(), d_out, max_B * sizeof(optc::GpuTokenLogprobPod), cudaMemcpyDeviceToHost));
    for (int r : {0, 15, 31}) {
        const auto ref = cpu_ref_top_logprobs(h_logits.data() + static_cast<size_t>(r) * V, V, h_chosen[r], 20);
        verify_pod_close(h_out[static_cast<size_t>(r)], ref, "bench_b32_parity");
    }

    const int warmup = bench_mode ? 10 : 2;
    const int iters  = bench_mode ? 50 : 5;
    cudaEvent_t ev0, ev1;
    CUDA_CK(cudaEventCreate(&ev0));
    CUDA_CK(cudaEventCreate(&ev1));

    for (int B : {1, 32}) {
        for (int k : {8, 20}) {
            for (int w = 0; w < warmup; ++w) {
                optc::kernels::launch_gpu_top_logprobs(d_logits, nullptr, d_chosen, nullptr, d_out, B, V, V, k, nullptr);
            }
            CUDA_CK(cudaDeviceSynchronize());
            CUDA_CK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                optc::kernels::launch_gpu_top_logprobs(d_logits, nullptr, d_chosen, nullptr, d_out, B, V, V, k, nullptr);
            }
            CUDA_CK(cudaEventRecord(ev1));
            CUDA_CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double total_us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
            const double us_per_row = total_us / static_cast<double>(B);
            std::printf("[BENCH] gpu_top_logprobs V=%d B=%2d top_k=%2d -> %.2f us total (%.2f us/row)\n",
                        V, B, k, total_us, us_per_row);
        }
    }

    CUDA_CK(cudaEventDestroy(ev1));
    CUDA_CK(cudaEventDestroy(ev0));
    CUDA_CK(cudaFree(d_out));
    CUDA_CK(cudaFree(d_chosen));
    CUDA_CK(cudaFree(d_logits));
}

} // namespace

int main(int argc, char** argv) {
    bool bench_mode = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) bench_mode = false;
    }

    test_realistic_vocab_and_modes();
    test_edge_cases_and_adversarial();
    run_microbenchmark(bench_mode);

    std::printf("[PASS] ALL Track D5 GPU top-logprobs kernel tests passed! (max_abs_err=%.3e vs FP64 CPU ref)\n",
                static_cast<double>(g_max_abs_err));
    return 0;
}
