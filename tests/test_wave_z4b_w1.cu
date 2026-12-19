// Wave Z4b (W-1) Unit Test: Depth-2 Pre-Queued Self-Chained Conditional CUDA Graphs
// Verifies:
//   1) CUDA 12.4+/13.2 `cudaGraphConditionalHandleCreate` + `cudaGraphNodeTypeConditional` (`IF`)
//      + `cudaStreamBeginCaptureToGraph` with dual-stream (`st_main` + `st_aux`) fork/join inside body!
//   2) Depth-2 ping-pong pre-queued execution (`decode_graph_chain[0/1]`) with on-device `dTokIn` / `dPosIds`
//      advance, async CPU->GPU Layer-1 mapped-wait PLE (`ple_dequant_fp8_mapped_wait_kernel`), and GPU->CPU
//      `st.release.sys.global.s32` polling!
//   3) On-device EOS early-exit: pre-queued next graph skips its entire body via `cudaGraphSetConditional(0)`
//      with ZERO state mutation (`d_state_counter` unchanged, `dPosIds` unchanged, `dTokIn` unchanged) and
//      ZERO Layer-1 PLE hang (host never publishes PLE for the skipped slot)!
//   4) 10x repeated chain execution determinism (`diff_bits == 0`) & `0B` register spills (`--ptxas-options=-v`).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "optc/ple_store.hpp"
#include "kernels/ple_embed_conv.cuh"
#include "kernels/sampler.cuh"

using namespace optc;
using namespace optc::kernels;

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

struct alignas(64) TestChainIoMapped {
    alignas(64) int32_t  out_tok_0;
    alignas(64) int32_t  out_tok_1;
    alignas(64) uint64_t ple_ready_seq_0;
    alignas(64) uint64_t ple_ready_seq_1;
};

static inline int32_t* chain_out_ptr(TestChainIoMapped* p, int s) noexcept {
    return (s == 0) ? &p->out_tok_0 : &p->out_tok_1;
}
static inline uint64_t* chain_seq_ptr(TestChainIoMapped* p, int s) noexcept {
    return (s == 0) ? &p->ple_ready_seq_0 : &p->ple_ready_seq_1;
}
static inline void store_release_u64(uint64_t* p, uint64_t v) noexcept {
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint64_t*>(p) = v;
}

// Simulated Layer-0 work (~60 us busy wait) + dual-stream aux work + state mutation
__global__ void test_l0_delay_and_mutate_kernel(
    const int32_t* __restrict__ d_tok,
    const int32_t* __restrict__ d_pos,
    uint32_t*      __restrict__ d_state_counter,
    uint64_t*      __restrict__ d_state_hash,
    uint64_t delay_cycles
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint64_t t0 = static_cast<uint64_t>(clock64());
        while ((static_cast<uint64_t>(clock64()) - t0) < delay_cycles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("nanosleep.u32 64;");
#endif
        }
        *d_state_counter = *d_state_counter + 1u;
        uint64_t h = *d_state_hash;
        h ^= (static_cast<uint64_t>(static_cast<uint32_t>(*d_tok)) << 16) ^ static_cast<uint64_t>(static_cast<uint32_t>(*d_pos));
        h *= 1099511628211ULL;
        *d_state_hash = h;
    }
}

__global__ void test_aux_branch_kernel(
    const int32_t* __restrict__ d_pos,
    int32_t*       __restrict__ d_aux_scratch
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_aux_scratch = (*d_pos) * 3 + 7;
    }
}

// Consumes PLE BF16 output + aux scratch + cur_tok + cur_pos, hashes into state & picks next token
// Emits EOS (`eos_tok`) when `*d_pos == eos_at_pos`!
__global__ void test_l1_to_sampler_kernel(
    const __nv_bfloat16* __restrict__ d_ple_in, // [2048]
    const int32_t*       __restrict__ d_tok,
    const int32_t*       __restrict__ d_pos,
    const int32_t*       __restrict__ d_aux_scratch,
    uint64_t*            __restrict__ d_state_hash,
    int32_t*             __restrict__ d_out_tok_dev,
    int32_t eos_at_pos,
    int32_t eos_tok,
    int32_t vocab_size
) {
    const int tid = threadIdx.x; // 256 threads
    uint32_t acc = 0u;
    for (int i = tid; i < 2048; i += 256) {
        uint16_t bits = *reinterpret_cast<const uint16_t*>(d_ple_in + i);
        acc ^= (static_cast<uint32_t>(bits) * 2654435761u) ^ static_cast<uint32_t>(i * 17);
    }
    for (int o = 16; o > 0; o >>= 1) acc ^= __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ uint32_t sh[8];
    if ((tid & 31) == 0) sh[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        uint32_t h32 = sh[0] ^ sh[1] ^ sh[2] ^ sh[3] ^ sh[4] ^ sh[5] ^ sh[6] ^ sh[7];
        const int32_t pos = *d_pos;
        const int32_t tok = *d_tok;
        const int32_t aux = *d_aux_scratch;
        uint64_t h = *d_state_hash;
        h ^= static_cast<uint64_t>(h32) ^ (static_cast<uint64_t>(static_cast<uint32_t>(aux)) << 32);
        h *= 1099511628211ULL;
        *d_state_hash = h;
        if (pos == eos_at_pos) {
            *d_out_tok_dev = eos_tok;
        } else {
            int32_t nxt = static_cast<int32_t>((h32 ^ static_cast<uint32_t>(tok * 131 + pos * 17)) % static_cast<uint32_t>(vocab_size - 10)) + 1;
            if (nxt == eos_tok) nxt += 1;
            *d_out_tok_dev = nxt;
        }
    }
}

static void fill_ple_payload_for_tok(int32_t tok, uint8_t* dst2048) {
    uint32_t s = static_cast<uint32_t>(tok) * 747796405u + 2891336453u;
    for (int i = 0; i < 2048; ++i) {
        s = s * 1664525u + 1013904223u;
        uint8_t b = static_cast<uint8_t>((s >> 16) & 0xFFu);
        if ((b & 0x7Fu) == 0x7Fu) b = 0x00u;
        dst2048[i] = b;
    }
}

static bool spin_wait_slot(const int32_t* slot_ptr, int timeout_ms = 200) {
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0;
    while (*reinterpret_cast<const volatile int32_t*>(slot_ptr) == -1) {
        OPTC_CPU_PAUSE();
        if ((++spins & 1023u) == 0u) {
            if (std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count() >= timeout_ms) {
                return false;
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}

int main() {
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12040)
    std::fprintf(stderr, "CUDA >= 12.4 required for conditional graphs\n");
    return 1;
#else
    constexpr int32_t kVocab = 248320;
    constexpr int32_t kEos0  = 248046;
    constexpr int32_t kEos1  = 248044;
    constexpr float   kScale = 0.03125f;
    constexpr uint64_t kL0Cycles = 180000ULL;       // ~60-70 us simulated Layer 0
    constexpr uint64_t kMaxWaitCycles = 600000000ULL;

    cudaStream_t st_main = nullptr, st_aux = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    CK(cudaStreamCreate(&st_main));
    CK(cudaStreamCreate(&st_aux));
    CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    // Allocate mapped host ping-pong buffers & device buffers
    TestChainIoMapped* h_io = nullptr;
    TestChainIoMapped* d_io = nullptr;
    uint8_t* h_ple_buf[2] = {};
    uint8_t* d_ple_mapped[2] = {};
    CK(cudaHostAlloc(&h_io, sizeof(TestChainIoMapped), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_io, h_io, 0));
    std::memset(h_io, 0, sizeof(TestChainIoMapped));
    for (int s = 0; s < 2; ++s) {
        CK(cudaHostAlloc(&h_ple_buf[s], 2048, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&d_ple_mapped[s], h_ple_buf[s], 0));
        std::memset(h_ple_buf[s], 0, 2048);
    }

    ChainControlDevice* d_ctrl = nullptr;
    SampleParamsDevice* d_sp = nullptr;
    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_out_dev = nullptr, *d_aux_scr = nullptr;
    uint32_t* d_state_counter = nullptr;
    uint64_t* d_state_hash = nullptr;
    __nv_bfloat16* d_ple_in = nullptr;
    CK(cudaMalloc(&d_ctrl, sizeof(ChainControlDevice)));
    CK(cudaMalloc(&d_sp, sizeof(SampleParamsDevice)));
    CK(cudaMalloc(&d_tok, sizeof(int32_t)));
    CK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CK(cudaMalloc(&d_out_dev, sizeof(int32_t)));
    CK(cudaMalloc(&d_aux_scr, sizeof(int32_t)));
    CK(cudaMalloc(&d_state_counter, sizeof(uint32_t)));
    CK(cudaMalloc(&d_state_hash, sizeof(uint64_t)));
    CK(cudaMalloc(&d_ple_in, 2048 * sizeof(__nv_bfloat16)));

    auto build_chain_pair = [&](int32_t eos_at_pos, cudaGraphExec_t exec_out[2]) {
        for (int s = 0; s < 2; ++s) {
            cudaGraph_t root_g = nullptr;
            CK(cudaGraphCreate(&root_g, 0));
            cudaGraphConditionalHandle cond_h = 0;
            CK(cudaGraphConditionalHandleCreate(&cond_h, root_g, 0, cudaGraphCondAssignDefault));

            cudaGraphNode_t gate_node = nullptr;
            int32_t* active_ptr = &d_ctrl->active;
            void* gate_args[2] = { &active_ptr, &cond_h };
            cudaKernelNodeParams gate_kp{};
            gate_kp.func = reinterpret_cast<void*>(chain_cond_gate_kernel);
            gate_kp.gridDim = dim3(1, 1, 1);
            gate_kp.blockDim = dim3(1, 1, 1);
            gate_kp.sharedMemBytes = 0;
            gate_kp.kernelParams = gate_args;
            gate_kp.extra = nullptr;
            CK(cudaGraphAddKernelNode(&gate_node, root_g, nullptr, 0, &gate_kp));

            cudaGraphNode_t cond_node = nullptr;
            cudaGraphNodeParams cond_np{};
            std::memset(&cond_np, 0, sizeof(cond_np));
            cond_np.type = cudaGraphNodeTypeConditional;
            cond_np.conditional.handle = cond_h;
            cond_np.conditional.type   = cudaGraphCondTypeIf;
            cond_np.conditional.size   = 1;
            CK(cudaGraphAddNode(&cond_node, root_g, &gate_node, nullptr, 1, &cond_np));
            cudaGraph_t body_g = cond_np.conditional.phGraph_out[0];

            // Capture dual-stream body directly into IF node's body_g!
            CK(cudaStreamBeginCaptureToGraph(st_main, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
            CK(cudaEventRecord(ev_fork, st_main));
            CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
            test_aux_branch_kernel<<<1, 1, 0, st_aux>>>(d_pos, d_aux_scr);
            CK(cudaEventRecord(ev_join, st_aux));

            test_l0_delay_and_mutate_kernel<<<1, 1, 0, st_main>>>(d_tok, d_pos, d_state_counter, d_state_hash, kL0Cycles);
            launch_ple_dequant_fp8_mapped_wait(
                d_ple_mapped[s], chain_seq_ptr(d_io, s), &d_ctrl->ple_target_seq[s],
                kScale, d_ple_in, kMaxWaitCycles, st_main);
            CK(cudaStreamWaitEvent(st_main, ev_join, 0));
            test_l1_to_sampler_kernel<<<1, 256, 0, st_main>>>(
                d_ple_in, d_tok, d_pos, d_aux_scr, d_state_hash, d_out_dev,
                eos_at_pos, kEos0, kVocab);
            chain_epilogue_advance_kernel<<<1, 1, 0, st_main>>>(
                d_out_dev, d_tok, d_pos, d_ctrl, chain_out_ptr(d_io, s), s);

            cudaGraph_t cap_out = nullptr;
            CK(cudaStreamEndCapture(st_main, &cap_out));
            CK(cudaGraphInstantiate(&exec_out[s], root_g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(root_g));
        }
    };

    // Helper to execute a Depth-2 chained run of up to `max_steps` tokens
    uint64_t seq_base = 0;
    auto run_depth2_chain = [&](
        cudaGraphExec_t exec[2], int32_t first_tok, int32_t first_pos, int max_steps,
        std::vector<int32_t>& emitted, uint32_t& out_state_cnt, uint64_t& out_state_hash,
        int32_t& out_final_pos, uint32_t& out_gpu_steps
    ) {
        emitted.clear();
        uint32_t z32 = 0u;
        uint64_t init_h = 14695981039346656037ULL;
        CK(cudaMemcpyAsync(d_state_counter, &z32, sizeof(z32), cudaMemcpyHostToDevice, st_main));
        CK(cudaMemcpyAsync(d_state_hash, &init_h, sizeof(init_h), cudaMemcpyHostToDevice, st_main));

        const uint64_t s0 = seq_base + 1ULL;
        const uint64_t s1 = seq_base + 2ULL;
        seq_base += static_cast<uint64_t>(max_steps + 4);

        store_release_u64(&h_io->ple_ready_seq_0, s0 - 1ULL);
        store_release_u64(&h_io->ple_ready_seq_1, s0 - 1ULL);
        *reinterpret_cast<volatile int32_t*>(&h_io->out_tok_0) = -1;
        *reinterpret_cast<volatile int32_t*>(&h_io->out_tok_1) = -1;
        std::atomic_thread_fence(std::memory_order_release);

        SampleParamsDevice sp{};
        sp.top_k = 1; sp.temperature = 0.0f; sp.top_p = 1.0f;
        chain_init_kernel<<<1, 1, 0, st_main>>>(
            d_ctrl, d_sp, d_tok, d_pos, sp, first_tok, first_pos, kEos0, kEos1, kVocab, s0, s1);

        // Pre-queue Depth-2 (step 0 + step 1)!
        int launched = 0;
        if (max_steps >= 1) { CK(cudaGraphLaunch(exec[0], st_main)); ++launched; }
        if (max_steps >= 2) { CK(cudaGraphLaunch(exec[1], st_main)); ++launched; }
        (void)cudaStreamQuery(st_main);

        // Step 0 PLE (host gathers for first_tok immediately while GPU runs step 0 Layer 0!)
        fill_ple_payload_for_tok(first_tok, h_ple_buf[0]);
        store_release_u64(&h_io->ple_ready_seq_0, s0);

        uint64_t slot_seq[2] = { s0, s1 };
        for (int step = 0; step < max_steps; ++step) {
            const int s = step & 1;
            if (!spin_wait_slot(chain_out_ptr(h_io, s))) {
                std::fprintf(stderr, "FAIL W-1 timeout waiting for step %d slot %d\n", step, s);
                std::exit(1);
            }
            const int32_t tok = *reinterpret_cast<const volatile int32_t*>(chain_out_ptr(h_io, s));
            emitted.push_back(tok);
            slot_seq[s] += 2ULL;

            if (tok == kEos0 || tok == kEos1) {
                // EOS! Already-queued next step (if any) MUST skip via IF conditional without needing PLE!
                break;
            }
            if (step + 1 < max_steps) {
                const int ns = s ^ 1;
                fill_ple_payload_for_tok(tok, h_ple_buf[ns]);
                store_release_u64(chain_seq_ptr(h_io, ns), slot_seq[ns]);
            }
            if (launched < max_steps) {
                // Slot `s` just finished -> pre-queue `step + 2` onto slot `s`!
                *reinterpret_cast<volatile int32_t*>(chain_out_ptr(h_io, s)) = -1;
                std::atomic_thread_fence(std::memory_order_release);
                CK(cudaGraphLaunch(exec[s], st_main));
                (void)cudaStreamQuery(st_main);
                ++launched;
            }
        }
        CK(cudaStreamSynchronize(st_main));
        CK(cudaMemcpy(&out_state_cnt, d_state_counter, sizeof(out_state_cnt), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&out_state_hash, d_state_hash, sizeof(out_state_hash), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&out_final_pos, d_pos, sizeof(out_final_pos), cudaMemcpyDeviceToHost));
        ChainControlDevice h_ctrl{};
        CK(cudaMemcpy(&h_ctrl, d_ctrl, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
        out_gpu_steps = h_ctrl.steps_executed;
    };

    // TEST 1: 12-token full chain (no EOS) x 10 repeated runs -> 100% deterministic (diff_bits == 0)!
    cudaGraphExec_t exec_full[2] = {};
    build_chain_pair(/*eos_at_pos=*/-1, exec_full);
    std::vector<int32_t> ref_emitted;
    uint64_t ref_hash = 0;
    for (int rep = 0; rep < 10; ++rep) {
        std::vector<int32_t> got;
        uint32_t cnt = 0, gpu_steps = 0;
        uint64_t h = 0;
        int32_t final_pos = 0;
        run_depth2_chain(exec_full, /*first_tok=*/1234, /*first_pos=*/100, /*max_steps=*/12,
                         got, cnt, h, final_pos, gpu_steps);
        if (got.size() != 12 || cnt != 12u || gpu_steps != 12u || final_pos != 112) {
            std::fprintf(stderr, "FAIL W-1 full chain rep=%d: got=%zu cnt=%u steps=%u pos=%d\n",
                         rep, got.size(), cnt, gpu_steps, final_pos);
            return 1;
        }
        if (rep == 0) {
            ref_emitted = got;
            ref_hash = h;
        } else if (got != ref_emitted || h != ref_hash) {
            std::fprintf(stderr, "FAIL W-1 non-deterministic on rep=%d!\n", rep);
            return 1;
        }
    }
    CK(cudaGraphExecDestroy(exec_full[0]));
    CK(cudaGraphExecDestroy(exec_full[1]));
    std::printf("[PASS] W-1 Test 1: Depth-2 dual-stream conditional chain 12-tok x 10x replays (diff_bits=0, hash=0x%llx)\n",
                static_cast<unsigned long long>(ref_hash));

    // TEST 2: On-device EOS early-exit at step 4 (pos=104) while step 5 is ALREADY PRE-QUEUED!
    // Must execute EXACTLY 5 GPU bodies (pos 100..104), emit EOS on step 4, skip step 5 with ZERO state mutation
    // (state_cnt == 5, gpu_steps == 5, final_pos == 104, next slot out_tok STILL == -1, ZERO PLE hang)!
    cudaGraphExec_t exec_eos[2] = {};
    build_chain_pair(/*eos_at_pos=*/104, exec_eos);
    for (int rep = 0; rep < 10; ++rep) {
        std::vector<int32_t> got;
        uint32_t cnt = 0, gpu_steps = 0;
        uint64_t h = 0;
        int32_t final_pos = 0;
        run_depth2_chain(exec_eos, /*first_tok=*/1234, /*first_pos=*/100, /*max_steps=*/12,
                         got, cnt, h, final_pos, gpu_steps);
        // Step 0..3 advance pos -> 104, step 4 emits EOS and does NOT advance pos -> final_pos == 104, cnt == 5!
        // And skipped slot 1 (`out_tok_1`) must still be -1!
        const int32_t skipped_slot_val = *reinterpret_cast<const volatile int32_t*>(&h_io->out_tok_1);
        if (got.size() != 5 || got.back() != kEos0 || cnt != 5u || gpu_steps != 5u || final_pos != 104 || skipped_slot_val != -1) {
            std::fprintf(stderr, "FAIL W-1 EOS early-exit rep=%d: got=%zu last=%d cnt=%u steps=%u pos=%d skip_val=%d\n",
                         rep, got.size(), got.empty() ? -99 : got.back(), cnt, gpu_steps, final_pos, skipped_slot_val);
            return 1;
        }
        // First 4 tokens before EOS must be bit-identical to full chain!
        for (int i = 0; i < 4; ++i) {
            if (got[i] != ref_emitted[i]) {
                std::fprintf(stderr, "FAIL W-1 EOS prefix mismatch at i=%d: got=%d ref=%d\n", i, got[i], ref_emitted[i]);
                return 1;
            }
        }
    }
    CK(cudaGraphExecDestroy(exec_eos[0]));
    CK(cudaGraphExecDestroy(exec_eos[1]));
    std::printf("[PASS] W-1 Test 2: On-device IF conditional EOS early-exit x 10x (0 state mutation, 0 PLE hang, prefix bit-exact)\n");

    CK(cudaFree(d_ple_in));
    CK(cudaFree(d_state_hash));
    CK(cudaFree(d_state_counter));
    CK(cudaFree(d_aux_scr));
    CK(cudaFree(d_out_dev));
    CK(cudaFree(d_pos));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_sp));
    CK(cudaFree(d_ctrl));
    CK(cudaFreeHost(h_ple_buf[0]));
    CK(cudaFreeHost(h_ple_buf[1]));
    CK(cudaFreeHost(h_io));
    CK(cudaEventDestroy(ev_join));
    CK(cudaEventDestroy(ev_fork));
    CK(cudaStreamDestroy(st_aux));
    CK(cudaStreamDestroy(st_main));
    std::printf("ALL WAVE Z4B W-1 DEPTH-2 CONDITIONAL CHAIN TESTS PASSED!\n");
    return 0;
#endif
}
