#pragma once
// Option C Milestone M3 — Zero-Repack C++20/CUDA `.optc` Runtime Loader & Execution Views (`runtime.hpp`)
// Loads `OPTCv001` 256B-aligned weight files straight into `StaticVramArena` with zero Python and zero repacking,
// wiring GPU-resident Router Top-K Sort (Kernel #8) -> Indirect CUDA-Graphed NVFP4 MoE (Kernel #5)
// -> H64-INT6 Dense (Kernel #4) -> INT6-g32 248K LM Head (Kernel #6) -> Argmax / Leviathan Verifier (Kernel #9)!

#include "optc/model_shape.hpp"
#include "optc/container.hpp"
#include "optc/arena.hpp"
#include "hc_fused_bf16.cuh"
#include "h64_int6_gemv.cuh"
#include "gdn_step_fused.cuh"
#include "qsa_rows_int8.cuh"
#include "moe_nvfp4_grouped.cuh"
#include "moe_nvfp4_tc_prefill.cuh"
#include "moe_nvfp4_bf16tc_decode.cuh"
#include "mxf4_dense_gemm.cuh"
#include "lm_head_int6_g32.cuh"
#include "router_topk_sort.cuh"
#include "sampler.cuh"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace optc {

struct H64Int6WeightView {
    const uint32_t* qlo = nullptr;
    const uint16_t* qhi = nullptr;
    const int8_t*   q8  = nullptr; // non-null when FMT_H64_INT8 (8.25 bpw)
    const __half*   sc  = nullptr;
    // Moonshot M1: NVFP4 / 1-Term mxf4nvf4 dense weights (non-null when FMT_NVFP4)
    const uint64_t* q4  = nullptr;
    const uint8_t*  s1  = nullptr;
    const float*    s2  = nullptr;
    // Wave F1: Native Blackwell per-row FP8-E4M3 dense weights (non-null when FMT_FP8_E4M3)
    const uint8_t*  fp8    = nullptr;
    const float*    fp8_sc = nullptr;
    int N = 0;
    int K = 0;
    bool is_int8()  const { return q8 != nullptr; }
    bool is_nvfp4() const { return q4 != nullptr; }
    bool is_fp8()   const { return fp8 != nullptr; }
};

inline void launch_h64_linear_prerot(
    const __nv_bfloat16* X_rot_scratch, const H64Int6WeightView& w,
    __nv_bfloat16* Y, int T, cudaStream_t stream = nullptr,
    float* splitk_buf = nullptr, bool force_tc_t1 = false,
    int8_t* prefill_xq8 = nullptr, float* prefill_xsc = nullptr
) {
    if (w.is_int8()) {
        kernels::launch_h64_int8_gemv_prerot(X_rot_scratch, w.q8, w.sc, Y, T, w.N, w.K, stream, splitk_buf, force_tc_t1, prefill_xq8, prefill_xsc);
    } else {
        kernels::launch_h64_int6_gemv_prerot(X_rot_scratch, w.qlo, w.qhi, w.sc, Y, T, w.N, w.K, stream, splitk_buf, force_tc_t1, prefill_xq8, prefill_xsc);
    }
}

inline void launch_h64_linear_v3(
    const __nv_bfloat16* X, __nv_bfloat16* X_rot_scratch, const H64Int6WeightView& w,
    __nv_bfloat16* Y, int T, cudaStream_t stream = nullptr,
    float* splitk_buf = nullptr, bool force_tc_t1 = false,
    int8_t* prefill_xq8 = nullptr, float* prefill_xsc = nullptr
) {
    if (w.is_int8()) {
        kernels::launch_h64_int8_gemv_v3(X, X_rot_scratch, w.q8, w.sc, Y, T, w.N, w.K, stream, splitk_buf, force_tc_t1, prefill_xq8, prefill_xsc);
    } else {
        kernels::launch_h64_int6_gemv_v3(X, X_rot_scratch, w.qlo, w.qhi, w.sc, Y, T, w.N, w.K, stream, splitk_buf, force_tc_t1, prefill_xq8, prefill_xsc);
    }
}

struct Nvfp4ExpertBankView {
    const uint64_t* wg_q4 = nullptr; const uint8_t* wg_s1 = nullptr; const float* wg_s2 = nullptr;
    const uint64_t* wu_q4 = nullptr; const uint8_t* wu_s1 = nullptr; const float* wu_s2 = nullptr;
    const uint64_t* wd_q4 = nullptr; const uint8_t* wd_s1 = nullptr; const float* wd_s2 = nullptr;
    const __nv_bfloat16* w_gate = nullptr; // [E, H] router weights
};

struct LmHeadInt6View {
    const uint32_t* qlo = nullptr;
    const uint16_t* qhi = nullptr;
    const __half*   sc  = nullptr;
    int V = 0;
    int H = 0;
};

struct DecodeScratch {
    int32_t* raw_exp = nullptr;
    float*   raw_w = nullptr;
    int32_t* d_U_active = nullptr;
    int32_t* active_exp = nullptr;
    int32_t* tok_offsets = nullptr;
    int32_t* tok_ids = nullptr;
    float*   tok_weights = nullptr;
    int32_t* tok_slot_map = nullptr;
    __nv_bfloat16* moe_mid = nullptr;
    __nv_bfloat16* moe_out_slots = nullptr;
    size_t   moe_out_slots_bytes = 0;
    float*   logits = nullptr;
    size_t   logits_f32_cap = 0;
    float*   argmax_blk_val = nullptr;
    int32_t* argmax_blk_idx = nullptr;
    int32_t* out_tokens = nullptr;
    int32_t* out_n_accept = nullptr;
    // Strike 7 & Wave 3C: Blackwell mxf4nvf4 decode workspaces (~216 KB for T<=32, K<=8)
    kernels::MoeTcPrefillWorkspace  moe_dec_ws{};
    kernels::MoeMxf4DecodeWorkspace moe_mxf4_dec_ws{};
    // Wave B: Blackwell native BF16-TC MoE decode workspace (~198 KB for E=256, I=512; T<=8, K<=8)
    kernels::MoeBf16TcWorkspace     moe_bf16tc_ws{};
    void*                           moe_bf16tc_ws_buf = nullptr;
    uint32_t* moe_t1_sync = nullptr; // [2] self-resetting turnstile + retire counter for T=1 persistent MoE
    int moe_dec_max_T = 0;
    // Rocket #5 & Wave 3C: Optional Large-T Blackwell mxf4nvf4 Tensor-Core MoE Prefill + Router v2 scratch
    int32_t* exp_counts = nullptr;
    int32_t* exp_cursor = nullptr;
    uint8_t* router_v2_local_rank  = nullptr; // [max_T * max_K]
    int32_t* router_v2_cta_off     = nullptr; // [ceil(max_T / 32) * 256]
    int32_t* router_v2_tile_exp    = nullptr; // [max_tiles]
    int32_t* router_v2_tile_m_off  = nullptr; // [max_tiles]
    int32_t* router_v2_tile_m_len  = nullptr; // [max_tiles]
    int32_t* router_v2_d_num_tiles = nullptr; // [1]
    int router_v2_max_T = 0;
    kernels::MoeTcPrefillWorkspace moe_tc_ws{};
    int moe_tc_max_T = 0;
    // Moonshot M1: NVFP4 / 1-Term mxf4nvf4 Dense scratch (allocated ONLY when model has NVFP4 dense weights!)
    uint32_t* mxf4_x_q4_main   = nullptr;
    uint8_t*  mxf4_x_s1_main   = nullptr;
    uint32_t* mxf4_x_q4_aux    = nullptr;
    uint8_t*  mxf4_x_s1_aux    = nullptr;
    float*    mxf4_splitk_main = nullptr;
    uint32_t* mxf4_done_main   = nullptr;
    float*    mxf4_splitk_aux  = nullptr;
    uint32_t* mxf4_done_aux    = nullptr;
    // Wave F1: Native Blackwell FP8-E4M3 Prefill activation scratch (allocated ONLY when model has FP8 dense weights!)
    uint8_t*  fp8_x_main   = nullptr;
    float*    fp8_xsc_main = nullptr;
    uint8_t*  fp8_x_aux    = nullptr;
    float*    fp8_xsc_aux  = nullptr;
    // Wave 4A: Zero-KLD SRAM-Fused Exact Dynamic HC8 scratch (T <= 64, ~300 KiB, zero Pool A/B aliasing!)
    void*     hc_dyn_ws        = nullptr;
    uint32_t* hc_dyn_sk_done   = nullptr;
    // Wave 5A3: Dedicated QSA grouped-indexer query-pool scratch (zero Pool A/B aliasing!)
    int32_t*  qsa_idx_q_i8_grp  = nullptr; // [qsa_idx_grp_max_T, idx_n_heads, D_idx/4]
    float*    qsa_idx_q_sc_grp  = nullptr; // [qsa_idx_grp_max_T, idx_n_heads]
    int32_t*  qsa_idx_pos_grp   = nullptr; // [qsa_idx_grp_max_T]
    int       qsa_idx_grp_max_T = 0;
};

class OptcRuntime {
public:
    ModelShape shape;
    StaticVramArena arena;
    DecodeScratch scratch;

    explicit OptcRuntime(const ModelShape& s, size_t arena_bytes)
        : shape(s), arena(arena_bytes) {
        shape.validate();
    }

    template <typename T>
    const T* upload_tensor(OptcReader& rd, const std::string& name, bool verify_checksum = true) {
        auto raw = rd.read_tensor(name, verify_checksum);
        T* d_ptr = reinterpret_cast<T*>(arena.alloc_typed<uint8_t>(raw.size()));
        OPTC_CK(cudaMemcpy(d_ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        return d_ptr;
    }

    H64Int6WeightView load_h64_linear(OptcReader& rd, const std::string& prefix, int N, int K, bool verify = true) {
        H64Int6WeightView v;
        v.N = N; v.K = K;
        if (rd.has(prefix + ".fp8")) {
            v.fp8    = upload_tensor<uint8_t>(rd, prefix + ".fp8", verify);
            v.fp8_sc = upload_tensor<float>(rd,   prefix + ".sc",  verify);
        } else if (rd.has(prefix + ".q4")) {
            v.q4 = upload_tensor<uint64_t>(rd, prefix + ".q4", verify);
            v.s1 = upload_tensor<uint8_t>(rd,  prefix + ".s1", verify);
            v.s2 = upload_tensor<float>(rd,    prefix + ".s2", verify);
        } else if (rd.has(prefix + ".q8")) {
            v.q8 = upload_tensor<int8_t>(rd, prefix + ".q8", verify);
            v.sc = upload_tensor<__half>(rd, prefix + ".sc", verify);
        } else {
            v.qlo = upload_tensor<uint32_t>(rd, prefix + ".qlo", verify);
            v.qhi = upload_tensor<uint16_t>(rd, prefix + ".qhi", verify);
            v.sc  = upload_tensor<__half>(rd, prefix + ".sc", verify);
        }
        return v;
    }

    Nvfp4ExpertBankView load_nvfp4_moe(OptcReader& rd, const std::string& prefix, bool verify = true) {
        Nvfp4ExpertBankView v;
        v.w_gate = upload_tensor<__nv_bfloat16>(rd, prefix + ".gate.weight", verify);
        v.wg_q4  = upload_tensor<uint64_t>(rd, prefix + ".experts.w_gate.q4", verify);
        v.wg_s1  = upload_tensor<uint8_t>(rd,  prefix + ".experts.w_gate.s1", verify);
        v.wg_s2  = upload_tensor<float>(rd,    prefix + ".experts.w_gate.s2", verify);
        v.wu_q4  = upload_tensor<uint64_t>(rd, prefix + ".experts.w_up.q4", verify);
        v.wu_s1  = upload_tensor<uint8_t>(rd,  prefix + ".experts.w_up.s1", verify);
        v.wu_s2  = upload_tensor<float>(rd,    prefix + ".experts.w_up.s2", verify);
        v.wd_q4  = upload_tensor<uint64_t>(rd, prefix + ".experts.w_down.q4", verify);
        v.wd_s1  = upload_tensor<uint8_t>(rd,  prefix + ".experts.w_down.s1", verify);
        v.wd_s2  = upload_tensor<float>(rd,    prefix + ".experts.w_down.s2", verify);
        return v;
    }

    LmHeadInt6View load_lm_head(OptcReader& rd, const std::string& prefix, int V, int H, bool verify = true) {
        LmHeadInt6View v;
        v.V = V; v.H = H;
        v.qlo = upload_tensor<uint32_t>(rd, prefix + ".qlo", verify);
        v.qhi = upload_tensor<uint16_t>(rd, prefix + ".qhi", verify);
        v.sc  = upload_tensor<__half>(rd, prefix + ".sc", verify);
        return v;
    }

    // M2A-EMA: Optional Causal EMA Sticky Router scalars (`router_ema_rho`, `router_ema_gamma`, FP32[L]).
    // Returns false with zero allocations when tensors are absent (100% backward compatible!).
    bool load_optional_causal_ema_router(
        OptcReader& rd,
        std::vector<float>& rho_out,
        std::vector<float>& gamma_out,
        bool verify = true
    ) const {
        rho_out.clear();
        gamma_out.clear();
        if (!rd.has("router_ema_rho") || !rd.has("router_ema_gamma")) return false;
        auto raw_r = rd.read_tensor("router_ema_rho", verify);
        auto raw_g = rd.read_tensor("router_ema_gamma", verify);
        const size_t need = static_cast<size_t>(shape.n_layers) * sizeof(float);
        if (raw_r.size() != need || raw_g.size() != need) {
            throw std::runtime_error(
                "OptcRuntime::load_optional_causal_ema_router: size mismatch (expected " +
                std::to_string(need) + " bytes, got rho=" + std::to_string(raw_r.size()) +
                ", gamma=" + std::to_string(raw_g.size()) + ")");
        }
        rho_out.resize(static_cast<size_t>(shape.n_layers));
        gamma_out.resize(static_cast<size_t>(shape.n_layers));
        std::memcpy(rho_out.data(), raw_r.data(), need);
        std::memcpy(gamma_out.data(), raw_g.data(), need);
        return true;
    }

    void allocate_decode_scratch(int max_T, int max_K = 8, int vocab_override = 0, int head_T_cap = 32) {
        int V = (vocab_override > 0) ? vocab_override : shape.vocab_size;
        const int eff_head_cap = (head_T_cap > 0) ? head_T_cap : 32;
        int max_slots = max_T * max_K;
        int max_U = (max_slots < shape.n_experts) ? max_slots : shape.n_experts;
        scratch.raw_exp       = arena.alloc_typed<int32_t>(max_slots);
        scratch.raw_w         = arena.alloc_typed<float>(max_slots);
        scratch.d_U_active    = arena.alloc_typed<int32_t>(1);
        scratch.active_exp    = arena.alloc_typed<int32_t>(max_U);
        scratch.tok_offsets   = arena.alloc_typed<int32_t>(max_U + 1);
        scratch.tok_ids       = arena.alloc_typed<int32_t>(max_slots);
        scratch.tok_weights   = arena.alloc_typed<float>(max_slots);
        scratch.tok_slot_map  = arena.alloc_typed<int32_t>(max_slots);
        const int dec_slots     = std::min(max_T, 32) * max_K;
        const int out_dec_slots = std::min(max_T, 64) * max_K;
        const size_t out_rows   = std::max(static_cast<size_t>(out_dec_slots), static_cast<size_t>(max_T));
        scratch.moe_mid         = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(dec_slots) * shape.moe_intermediate);
        scratch.moe_out_slots   = arena.alloc_typed<__nv_bfloat16>(out_rows * shape.hidden_size);
        scratch.moe_out_slots_bytes = out_rows * static_cast<size_t>(shape.hidden_size) * sizeof(__nv_bfloat16);
        const int head_T      = (max_T < eff_head_cap) ? max_T : eff_head_cap;
        const size_t tidar_lg = static_cast<size_t>(head_T) * shape.n_experts * std::max(1, shape.hidden_size / 256);
        const size_t logit_n  = std::max({static_cast<size_t>(head_T) * V, static_cast<size_t>(max_T) * shape.n_experts, tidar_lg});
        scratch.logits        = arena.alloc_typed<float>(logit_n);
        scratch.logits_f32_cap = logit_n;
        const size_t argmax_blk_n = std::max(
            static_cast<size_t>(head_T) * 256,
            static_cast<size_t>(std::min(head_T, 16)) * static_cast<size_t>(kernels::kLmHeadFusedTopk680Blocks)
        ) * kernels::kMaxGumbelTopK;
        scratch.argmax_blk_val = arena.alloc_typed<float>(argmax_blk_n);
        scratch.argmax_blk_idx = arena.alloc_typed<int32_t>(argmax_blk_n);
        scratch.out_tokens    = arena.alloc_typed<int32_t>(max_T);
        scratch.out_n_accept  = arena.alloc_typed<int32_t>(1);
        scratch.moe_t1_sync   = arena.alloc_typed<uint32_t>(2);
        OPTC_CK(cudaMemset(scratch.moe_t1_sync, 0, 2 * sizeof(uint32_t)));
        if (shape.n_experts > 0 && shape.n_experts <= 256 && (shape.n_experts % 16) == 0 &&
            (shape.hidden_size % 32) == 0 && (shape.moe_intermediate % 128) == 0) {
            const size_t bf16tc_bytes = kernels::moe_bf16tc_workspace_bytes(shape.n_experts, shape.moe_intermediate);
            scratch.moe_bf16tc_ws_buf = arena.alloc_typed<uint8_t>(bf16tc_bytes);
            scratch.moe_bf16tc_ws = kernels::make_moe_bf16tc_workspace(
                scratch.moe_bf16tc_ws_buf, shape.n_experts, shape.moe_intermediate);
            OPTC_CK(kernels::init_moe_bf16tc_workspace(scratch.moe_bf16tc_ws));
        }
        if ((shape.hidden_size % 256) == 0 && (shape.moe_intermediate % 128) == 0) {
            const int dT = head_T;
            const int dM = dT * max_K;
            scratch.moe_dec_ws.x_q4_hi = arena.alloc_typed<uint32_t>(static_cast<size_t>(dT) * (shape.hidden_size >> 3));
            scratch.moe_dec_ws.x_s1_hi = arena.alloc_typed<uint8_t>(static_cast<size_t>(dT) * (shape.hidden_size >> 4));
            scratch.moe_dec_ws.x_q4_lo = arena.alloc_typed<uint32_t>(static_cast<size_t>(dT) * (shape.hidden_size >> 3));
            scratch.moe_dec_ws.x_s1_lo = arena.alloc_typed<uint8_t>(static_cast<size_t>(dT) * (shape.hidden_size >> 4));
            scratch.moe_dec_ws.m_q4_hi = arena.alloc_typed<uint32_t>(static_cast<size_t>(dM) * (shape.moe_intermediate >> 3));
            scratch.moe_dec_ws.m_s1_hi = arena.alloc_typed<uint8_t>(static_cast<size_t>(dM) * (shape.moe_intermediate >> 4));
            scratch.moe_dec_ws.m_q4_lo = arena.alloc_typed<uint32_t>(static_cast<size_t>(dM) * (shape.moe_intermediate >> 3));
            scratch.moe_dec_ws.m_s1_lo = arena.alloc_typed<uint8_t>(static_cast<size_t>(dM) * (shape.moe_intermediate >> 4));
            scratch.moe_mxf4_dec_ws.x_q4_hi = scratch.moe_dec_ws.x_q4_hi;
            scratch.moe_mxf4_dec_ws.x_s1_hi = scratch.moe_dec_ws.x_s1_hi;
            scratch.moe_mxf4_dec_ws.x_q4_lo = scratch.moe_dec_ws.x_q4_lo;
            scratch.moe_mxf4_dec_ws.x_s1_lo = scratch.moe_dec_ws.x_s1_lo;
            scratch.moe_mxf4_dec_ws.m_q4_hi = scratch.moe_dec_ws.m_q4_hi;
            scratch.moe_mxf4_dec_ws.m_s1_hi = scratch.moe_dec_ws.m_s1_hi;
            scratch.moe_mxf4_dec_ws.m_q4_lo = scratch.moe_dec_ws.m_q4_lo;
            scratch.moe_mxf4_dec_ws.m_s1_lo = scratch.moe_dec_ws.m_s1_lo;
            scratch.moe_mxf4_dec_ws.y_f32   = arena.alloc_typed<float>(static_cast<size_t>(dT) * shape.hidden_size);
            scratch.moe_mxf4_dec_ws.d_sync  = arena.alloc_typed<uint32_t>(6);
            OPTC_CK(cudaMemset(scratch.moe_mxf4_dec_ws.d_sync, 0, 6 * sizeof(uint32_t)));
            scratch.moe_dec_max_T = dT;
        }
        if (shape.hc_lowrank > 0) {
            const size_t hc_ws_bytes = std::max(
                kernels::hc_dyn_sram_fused_workspace_bytes(64, shape.hidden_size, shape.hc_lowrank),
                kernels::hc_dyn_nvfp4_workspace_bytes(64, shape.hidden_size, shape.hc_lowrank));
            scratch.hc_dyn_ws = arena.alloc_typed<uint8_t>(hc_ws_bytes);
            OPTC_CK(cudaMemset(scratch.hc_dyn_ws, 0, hc_ws_bytes));
            const int hc_sk_n = std::max({64, (shape.hc_lowrank >> 4) + 1, (max_T + 63) / 64 + 16});
            scratch.hc_dyn_sk_done = arena.alloc_typed<uint32_t>(hc_sk_n);
            OPTC_CK(cudaMemset(scratch.hc_dyn_sk_done, 0, static_cast<size_t>(hc_sk_n) * sizeof(uint32_t)));
        }
    }

    void allocate_mxf4_dense_scratch(int max_T, int max_N_main, int max_K_main, int max_N_aux, int max_K_aux) {
        const int sk_T = (max_T < 32) ? max_T : 32;
        if (max_K_main >= 128 && (max_K_main % 16) == 0) {
            scratch.mxf4_x_q4_main = arena.alloc_typed<uint32_t>(static_cast<size_t>(max_T) * (max_K_main >> 3));
            scratch.mxf4_x_s1_main = arena.alloc_typed<uint8_t>(static_cast<size_t>(max_T) * (max_K_main >> 4));
        }
        if (max_K_aux >= 128 && (max_K_aux % 16) == 0) {
            scratch.mxf4_x_q4_aux = arena.alloc_typed<uint32_t>(static_cast<size_t>(max_T) * (max_K_aux >> 3));
            scratch.mxf4_x_s1_aux = arena.alloc_typed<uint8_t>(static_cast<size_t>(max_T) * (max_K_aux >> 4));
        }
        // `mxf4_dense_pick_splitk(N, K)` doubles `sk` while `n_tiles * sk < 512`, so for ANY `N <= max_N`
        // `n_tiles * sk` can reach `< 1024` (e.g. N=3072 -> 48*16=768 even when max_N=4096 -> 64*8=512!).
        // Reserve `max(1024, max_tiles) * sk_T * 64` floats so NO smaller projection can ever overflow into `done_ctr`!
        const int max_tiles_m = (max_N_main + 63) / 64;
        const size_t sk_m = std::max({
            kernels::mxf4_dense_splitk_scratch_floats(sk_T, max_N_main, max_K_main),
            static_cast<size_t>(std::max(1024, max_tiles_m)) * static_cast<size_t>(sk_T) * 64ULL});
        scratch.mxf4_splitk_main = arena.alloc_typed<float>(sk_m);
        scratch.mxf4_done_main   = arena.alloc_typed<uint32_t>(std::max(1, max_tiles_m));
        OPTC_CK(cudaMemset(scratch.mxf4_done_main, 0, static_cast<size_t>(std::max(1, max_tiles_m)) * sizeof(uint32_t)));

        const int max_tiles_a = (max_N_aux + 63) / 64;
        const size_t sk_a = std::max({
            kernels::mxf4_dense_splitk_scratch_floats(sk_T, max_N_aux, max_K_aux),
            static_cast<size_t>(std::max(1024, max_tiles_a)) * static_cast<size_t>(sk_T) * 64ULL});
        scratch.mxf4_splitk_aux = arena.alloc_typed<float>(sk_a);
        scratch.mxf4_done_aux   = arena.alloc_typed<uint32_t>(std::max(1, max_tiles_a));
        OPTC_CK(cudaMemset(scratch.mxf4_done_aux, 0, static_cast<size_t>(std::max(1, max_tiles_a)) * sizeof(uint32_t)));
    }

    void allocate_fp8_dense_scratch(int max_T, int max_K_main, int max_K_aux) {
        if (max_T <= 0) return;
        if (max_K_main > 0) {
            scratch.fp8_x_main   = arena.alloc_typed<uint8_t>(static_cast<size_t>(max_T) * max_K_main);
            scratch.fp8_xsc_main = arena.alloc_typed<float>(static_cast<size_t>(max_T));
        }
        if (max_K_aux > 0) {
            scratch.fp8_x_aux   = arena.alloc_typed<uint8_t>(static_cast<size_t>(max_T) * max_K_aux);
            scratch.fp8_xsc_aux = arena.alloc_typed<float>(static_cast<size_t>(max_T));
        }
    }

    void allocate_qsa_idx_group_scratch(int max_T) {
        if (max_T < 2 || shape.idx_n_heads <= 0 || shape.idx_head_dim <= 0) return;
        const int max_T_grp = (max_T + 1) / 2;
        scratch.qsa_idx_q_i8_grp  = arena.alloc_typed<int32_t>(static_cast<size_t>(max_T_grp) * shape.idx_n_heads * (shape.idx_head_dim >> 2));
        scratch.qsa_idx_q_sc_grp  = arena.alloc_typed<float>(static_cast<size_t>(max_T_grp) * shape.idx_n_heads);
        scratch.qsa_idx_pos_grp   = arena.alloc_typed<int32_t>(static_cast<size_t>(max_T_grp));
        scratch.qsa_idx_grp_max_T = max_T_grp;
    }

    size_t moe_tc_prefill_workspace_bytes(int max_T, int max_K = 8) const {
        if (max_T < 64 || (shape.hidden_size % 128) != 0 || (shape.moe_intermediate % 128) != 0) return 0;
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const int M = max_T * max_K;
        const int H = shape.hidden_size;
        const int I = shape.moe_intermediate;
        const size_t max_tiles = static_cast<size_t>(shape.n_experts + (M + 31) / 32 + 16);
        const size_t rv2_ctas  = static_cast<size_t>((max_T + 15) / 16);
        size_t tot = 0;
        tot += align256(static_cast<size_t>(max_T) * (H >> 3) * sizeof(uint32_t)) * 2;
        tot += align256(static_cast<size_t>(max_T) * (H >> 4) * sizeof(uint8_t))  * 2;
        tot += align256(static_cast<size_t>(M) * (I >> 3) * sizeof(uint32_t))     * 2;
        tot += align256(static_cast<size_t>(M) * (I >> 4) * sizeof(uint8_t))      * 2;
        tot += align256(max_tiles * sizeof(kernels::MoeTcTile));
        tot += align256(sizeof(int32_t));
        // Track A A2: Mixed-TM tail buckets (at most n_experts tiles each!)
        tot += align256(static_cast<size_t>(shape.n_experts) * sizeof(kernels::MoeTcTile)) * 2;
        tot += align256(sizeof(int32_t)) * 2;
        // Wave 3C Router Prefill v2 (BM=32) scratch (~170 KB @ T=4K)
        tot += align256(static_cast<size_t>(M) * sizeof(uint8_t));
        tot += align256(rv2_ctas * 256ULL * sizeof(int32_t));
        tot += align256(max_tiles * sizeof(int32_t)) * 3;
        tot += align256(sizeof(int32_t));
        return tot;
    }

    void allocate_moe_tc_prefill_scratch(int max_T, int max_K = 8, void* aliased_ws = nullptr, size_t aliased_bytes = 0) {
        if (max_T < 64 || (shape.hidden_size % 128) != 0 || (shape.moe_intermediate % 128) != 0) return;
        const int M = max_T * max_K;
        const int H = shape.hidden_size;
        const int I = shape.moe_intermediate;
        const size_t max_tiles = static_cast<size_t>(shape.n_experts + (M + 31) / 32 + 16);
        const size_t rv2_ctas  = static_cast<size_t>((max_T + 15) / 16);
        // exp_counts stays non-aliased and zeroed once at startup (reset inside router_prefill_prefix_sum_kernel / prefix_tiles_v2!)
        scratch.exp_counts = arena.alloc_typed<int32_t>(shape.n_experts);
        OPTC_CK(cudaMemset(scratch.exp_counts, 0, static_cast<size_t>(shape.n_experts) * sizeof(int32_t)));
        scratch.exp_cursor = arena.alloc_typed<int32_t>(shape.n_experts);
        const size_t need = moe_tc_prefill_workspace_bytes(max_T, max_K);
        if (aliased_ws != nullptr && aliased_bytes >= need) {
            auto align256 = [](uintptr_t p) -> uintptr_t { return (p + 255ULL) & ~255ULL; };
            uintptr_t cur = reinterpret_cast<uintptr_t>(aliased_ws);
            auto carve = [&](size_t bytes) -> void* {
                cur = align256(cur);
                void* p = reinterpret_cast<void*>(cur);
                cur += bytes;
                return p;
            };
            scratch.moe_tc_ws.x_q4_hi   = static_cast<uint32_t*>(carve(static_cast<size_t>(max_T) * (H >> 3) * sizeof(uint32_t)));
            scratch.moe_tc_ws.x_s1_hi   = static_cast<uint8_t*>(carve(static_cast<size_t>(max_T) * (H >> 4) * sizeof(uint8_t)));
            scratch.moe_tc_ws.x_q4_lo   = static_cast<uint32_t*>(carve(static_cast<size_t>(max_T) * (H >> 3) * sizeof(uint32_t)));
            scratch.moe_tc_ws.x_s1_lo   = static_cast<uint8_t*>(carve(static_cast<size_t>(max_T) * (H >> 4) * sizeof(uint8_t)));
            scratch.moe_tc_ws.m_q4_hi   = static_cast<uint32_t*>(carve(static_cast<size_t>(M) * (I >> 3) * sizeof(uint32_t)));
            scratch.moe_tc_ws.m_s1_hi   = static_cast<uint8_t*>(carve(static_cast<size_t>(M) * (I >> 4) * sizeof(uint8_t)));
            scratch.moe_tc_ws.m_q4_lo   = static_cast<uint32_t*>(carve(static_cast<size_t>(M) * (I >> 3) * sizeof(uint32_t)));
            scratch.moe_tc_ws.m_s1_lo   = static_cast<uint8_t*>(carve(static_cast<size_t>(M) * (I >> 4) * sizeof(uint8_t)));
            scratch.moe_tc_ws.tiles     = static_cast<kernels::MoeTcTile*>(carve(max_tiles * sizeof(kernels::MoeTcTile)));
            scratch.moe_tc_ws.d_n_tiles = static_cast<int32_t*>(carve(sizeof(int32_t)));
            scratch.moe_tc_ws.tiles_b64     = static_cast<kernels::MoeTcTile*>(carve(static_cast<size_t>(shape.n_experts) * sizeof(kernels::MoeTcTile)));
            scratch.moe_tc_ws.tiles_b32     = static_cast<kernels::MoeTcTile*>(carve(static_cast<size_t>(shape.n_experts) * sizeof(kernels::MoeTcTile)));
            scratch.moe_tc_ws.d_n_tiles_b64 = static_cast<int32_t*>(carve(sizeof(int32_t)));
            scratch.moe_tc_ws.d_n_tiles_b32 = static_cast<int32_t*>(carve(sizeof(int32_t)));
            scratch.router_v2_local_rank  = static_cast<uint8_t*>(carve(static_cast<size_t>(M) * sizeof(uint8_t)));
            scratch.router_v2_cta_off     = static_cast<int32_t*>(carve(rv2_ctas * 256ULL * sizeof(int32_t)));
            scratch.router_v2_tile_exp    = static_cast<int32_t*>(carve(max_tiles * sizeof(int32_t)));
            scratch.router_v2_tile_m_off  = static_cast<int32_t*>(carve(max_tiles * sizeof(int32_t)));
            scratch.router_v2_tile_m_len  = static_cast<int32_t*>(carve(max_tiles * sizeof(int32_t)));
            scratch.router_v2_d_num_tiles = static_cast<int32_t*>(carve(sizeof(int32_t)));
        } else {
            scratch.moe_tc_ws.x_q4_hi = arena.alloc_typed<uint32_t>(static_cast<size_t>(max_T) * (H >> 3));
            scratch.moe_tc_ws.x_s1_hi = arena.alloc_typed<uint8_t>(static_cast<size_t>(max_T) * (H >> 4));
            scratch.moe_tc_ws.x_q4_lo = arena.alloc_typed<uint32_t>(static_cast<size_t>(max_T) * (H >> 3));
            scratch.moe_tc_ws.x_s1_lo = arena.alloc_typed<uint8_t>(static_cast<size_t>(max_T) * (H >> 4));
            scratch.moe_tc_ws.m_q4_hi = arena.alloc_typed<uint32_t>(static_cast<size_t>(M) * (I >> 3));
            scratch.moe_tc_ws.m_s1_hi = arena.alloc_typed<uint8_t>(static_cast<size_t>(M) * (I >> 4));
            scratch.moe_tc_ws.m_q4_lo = arena.alloc_typed<uint32_t>(static_cast<size_t>(M) * (I >> 3));
            scratch.moe_tc_ws.m_s1_lo = arena.alloc_typed<uint8_t>(static_cast<size_t>(M) * (I >> 4));
            scratch.moe_tc_ws.tiles   = arena.alloc_typed<kernels::MoeTcTile>(max_tiles);
            scratch.moe_tc_ws.d_n_tiles = arena.alloc_typed<int32_t>(1);
            scratch.moe_tc_ws.tiles_b64     = arena.alloc_typed<kernels::MoeTcTile>(shape.n_experts);
            scratch.moe_tc_ws.tiles_b32     = arena.alloc_typed<kernels::MoeTcTile>(shape.n_experts);
            scratch.moe_tc_ws.d_n_tiles_b64 = arena.alloc_typed<int32_t>(1);
            scratch.moe_tc_ws.d_n_tiles_b32 = arena.alloc_typed<int32_t>(1);
            scratch.router_v2_local_rank  = arena.alloc_typed<uint8_t>(static_cast<size_t>(M));
            scratch.router_v2_cta_off     = arena.alloc_typed<int32_t>(rv2_ctas * 256ULL);
            scratch.router_v2_tile_exp    = arena.alloc_typed<int32_t>(max_tiles);
            scratch.router_v2_tile_m_off  = arena.alloc_typed<int32_t>(max_tiles);
            scratch.router_v2_tile_m_len  = arena.alloc_typed<int32_t>(max_tiles);
            scratch.router_v2_d_num_tiles = arena.alloc_typed<int32_t>(1);
        }
        scratch.moe_tc_max_T    = max_T;
        scratch.router_v2_max_T = max_T;
    }

    // Rocket #5: 100% GPU-routed Blackwell sm_120a mxf4nvf4 2-Term Lossless Tensor-Core MoE Prefill!
    void run_moe_layer_tc_prefill(
        const Nvfp4ExpertBankView& moe,
        const __nv_bfloat16* X,
        __nv_bfloat16* Y,
        int T,
        int layer_idx,
        cudaStream_t stream = nullptr,
        const kernels::RouterCausalEmaArgs* ema = nullptr
    ) {
        const int K = shape.layer_top_k[layer_idx];
        const int M_total = T * K;
        const int U_grid = (M_total < shape.n_experts) ? M_total : shape.n_experts;
        kernels::launch_router_topk_prefill(
            X, moe.w_gate, scratch.logits, scratch.raw_exp, scratch.raw_w,
            scratch.exp_counts, scratch.exp_cursor,
            scratch.d_U_active, scratch.active_exp, scratch.tok_offsets,
            scratch.tok_ids, scratch.tok_weights, scratch.tok_slot_map,
            T, shape.hidden_size, shape.n_experts, K, stream, ema
        );
        kernels::launch_moe_nvfp4_tc_prefill<true>(
            X,
            moe.wg_q4, moe.wg_s1, moe.wg_s2,
            moe.wu_q4, moe.wu_s1, moe.wu_s2,
            moe.wd_q4, moe.wd_s1, moe.wd_s2,
            scratch.active_exp, scratch.tok_offsets, scratch.tok_ids,
            scratch.tok_weights,
            scratch.moe_mid, scratch.moe_out_slots,
            scratch.moe_tc_ws,
            T, M_total, U_grid, shape.hidden_size, shape.moe_intermediate, stream,
            scratch.d_U_active
        );
        kernels::moe_deterministic_reduce_vec_kernel<<<T, 256, 0, stream>>>(
            scratch.moe_out_slots, scratch.tok_slot_map, Y, T, K, shape.hidden_size);
    }

    void run_moe_layer_tc_prefill_to_slots(
        const Nvfp4ExpertBankView& moe,
        const __nv_bfloat16* X,
        int T,
        int layer_idx,
        cudaStream_t stream = nullptr,
        __nv_bfloat16* mid_override = nullptr,
        __nv_bfloat16* slots_override = nullptr,
        const kernels::RouterCausalEmaArgs* ema = nullptr
    ) {
        const int K = shape.layer_top_k[layer_idx];
        const int M_total = T * K;
        const int U_grid = (M_total < shape.n_experts) ? M_total : shape.n_experts;
        kernels::launch_router_topk_prefill(
            X, moe.w_gate, scratch.logits, scratch.raw_exp, scratch.raw_w,
            scratch.exp_counts, scratch.exp_cursor,
            scratch.d_U_active, scratch.active_exp, scratch.tok_offsets,
            scratch.tok_ids, scratch.tok_weights, scratch.tok_slot_map,
            T, shape.hidden_size, shape.n_experts, K, stream, ema
        );
        kernels::launch_moe_nvfp4_tc_prefill<true>(
            X,
            moe.wg_q4, moe.wg_s1, moe.wg_s2,
            moe.wu_q4, moe.wu_s1, moe.wu_s2,
            moe.wd_q4, moe.wd_s1, moe.wd_s2,
            scratch.active_exp, scratch.tok_offsets, scratch.tok_ids,
            scratch.tok_weights,
            mid_override ? mid_override : scratch.moe_mid,
            slots_override ? slots_override : scratch.moe_out_slots,
            scratch.moe_tc_ws,
            T, M_total, U_grid, shape.hidden_size, shape.moe_intermediate, stream,
            scratch.d_U_active
        );
    }

    // Wave B2-v2 + Wave 3C: Router v2 (BM=32 cp.async atomic-free) + 1-Term BM=128 GU+SwiGLU + Coalesced Down!
    bool prefill_moe_one_term = false;
    bool use_w3c_router_prefill_v2 = true;
    bool use_w3c_moe_prefill_bm128 = true;
    void run_moe_layer_tc_prefill_to_bf16(
        const Nvfp4ExpertBankView& moe,
        const __nv_bfloat16* X,
        int T,
        int layer_idx,
        cudaStream_t stream = nullptr,
        const kernels::RouterCausalEmaArgs* ema = nullptr,
        __nv_bfloat16* out_slots_override = nullptr,
        bool write_out_slots = false,
        __nv_bfloat16* reduced_bf16_out = nullptr,
        bool* out_did_stripe_reduce = nullptr,
        const __nv_bfloat16* w_sh_gate = nullptr,
        float* gsh_out = nullptr,
        bool* out_did_gsh = nullptr,
        int h_stripe_override = 0
    ) {
        if (out_did_stripe_reduce != nullptr) *out_did_stripe_reduce = false;
        if (out_did_gsh != nullptr) *out_did_gsh = false;
        const int K = shape.layer_top_k[layer_idx];
        const int M_total = T * K;
        const int U_grid = (M_total < shape.n_experts) ? M_total : shape.n_experts;
        const bool use_ema   = (ema != nullptr && ema->enabled());
        const bool run_bm128 = prefill_moe_one_term && use_w3c_moe_prefill_bm128 && (T >= 512)
                            && ((shape.hidden_size % 128) == 0) && ((shape.moe_intermediate % 128) == 0);
        const bool run_rv2   = !use_ema && use_w3c_router_prefill_v2 && (T >= 512) && (shape.n_experts == 256)
                            && ((shape.hidden_size % 64) == 0) && (K >= 1) && (K <= 8)
                            && (scratch.router_v2_max_T >= T) && (scratch.router_v2_cta_off != nullptr);
        if (run_rv2) {
            kernels::launch_router_prefill_v3(
                X, moe.w_gate,
                scratch.raw_exp, scratch.raw_w,
                scratch.router_v2_local_rank, scratch.router_v2_cta_off,
                scratch.exp_counts, scratch.exp_cursor,
                scratch.d_U_active, scratch.active_exp, scratch.tok_offsets,
                scratch.tok_ids, scratch.tok_weights, scratch.tok_slot_map,
                scratch.router_v2_tile_exp, scratch.router_v2_tile_m_off, scratch.router_v2_tile_m_len,
                scratch.router_v2_d_num_tiles,
                T, shape.hidden_size, shape.n_experts, K,
                /*tile_m=*/run_bm128 ? 128 : 64, stream,
                w_sh_gate, gsh_out, out_did_gsh
            );
        } else {
            kernels::launch_router_topk_prefill(
                X, moe.w_gate, scratch.logits, scratch.raw_exp, scratch.raw_w,
                scratch.exp_counts, scratch.exp_cursor,
                scratch.d_U_active, scratch.active_exp, scratch.tok_offsets,
                scratch.tok_ids, scratch.tok_weights, scratch.tok_slot_map,
                T, shape.hidden_size, shape.n_experts, K, stream, ema
            );
        }
        __nv_bfloat16* y_dst = (out_slots_override != nullptr) ? out_slots_override : scratch.moe_out_slots;
        if (run_bm128) {
            kernels::launch_moe_nvfp4_tc_prefill_to_bf16_bm128_1t(
                X,
                moe.wg_q4, moe.wg_s1, moe.wg_s2,
                moe.wu_q4, moe.wu_s1, moe.wu_s2,
                moe.wd_q4, moe.wd_s1, moe.wd_s2,
                scratch.active_exp, scratch.tok_offsets, scratch.tok_ids,
                scratch.tok_weights,
                y_dst,
                scratch.moe_tc_ws,
                T, M_total, U_grid, shape.hidden_size, shape.moe_intermediate, stream,
                scratch.d_U_active,
                /*swizzle_l2=*/true, -1, -1, -1, -1, -1, -1, write_out_slots,
                scratch.tok_slot_map, reduced_bf16_out, K, out_did_stripe_reduce,
                shape.n_experts, h_stripe_override
            );
        } else if (prefill_moe_one_term) {
            kernels::launch_moe_nvfp4_tc_prefill_to_bf16<false>(
                X,
                moe.wg_q4, moe.wg_s1, moe.wg_s2,
                moe.wu_q4, moe.wu_s1, moe.wu_s2,
                moe.wd_q4, moe.wd_s1, moe.wd_s2,
                scratch.active_exp, scratch.tok_offsets, scratch.tok_ids,
                scratch.tok_weights,
                y_dst,
                scratch.moe_tc_ws,
                T, M_total, U_grid, shape.hidden_size, shape.moe_intermediate, stream,
                scratch.d_U_active,
                /*swizzle_l2=*/true, write_out_slots
            );
        } else {
            kernels::launch_moe_nvfp4_tc_prefill_to_bf16<true>(
                X,
                moe.wg_q4, moe.wg_s1, moe.wg_s2,
                moe.wu_q4, moe.wu_s1, moe.wu_s2,
                moe.wd_q4, moe.wd_s1, moe.wd_s2,
                scratch.active_exp, scratch.tok_offsets, scratch.tok_ids,
                scratch.tok_weights,
                y_dst,
                scratch.moe_tc_ws,
                T, M_total, U_grid, shape.hidden_size, shape.moe_intermediate, stream,
                scratch.d_U_active,
                /*swizzle_l2=*/true, write_out_slots
            );
        }
    }

    // 100% GPU-routed, CUDA-Graph-capturable MoE layer execution up to OutSlots (for fused Shared+HC epilogue!)
    // decode_moe_mxf4_mode: 0 = exact BF16/FP16 MoE (default), 1 = 1-Term mxf4nvf4 TC, 2 = 2-Term lossless mxf4nvf4 TC
    int decode_moe_mxf4_mode = 0;
    void run_moe_layer_to_slots(
        const Nvfp4ExpertBankView& moe,
        const __nv_bfloat16* X,
        int T,
        int layer_idx,
        cudaStream_t stream = nullptr,
        bool force_tc_t1 = false,
        const kernels::RouterCausalEmaArgs* ema = nullptr
    ) {
        const int K = shape.layer_top_k[layer_idx];
        const int U_grid = (T * K < shape.n_experts) ? (T * K) : shape.n_experts;
        kernels::launch_router_topk_sort(
            X, moe.w_gate, scratch.logits, scratch.raw_exp, scratch.raw_w,
            scratch.d_U_active, scratch.active_exp, scratch.tok_offsets,
            scratch.tok_ids, scratch.tok_weights, scratch.tok_slot_map,
            T, shape.hidden_size, shape.n_experts, K, stream, force_tc_t1, ema
        );
        (void)force_tc_t1;
        if (decode_moe_mxf4_mode == 2 && scratch.moe_dec_max_T >= T && T >= 2 && T <= 12) {
            kernels::launch_moe_nvfp4_mxf4_decode_to_slots<true>(
                X,
                moe.wg_q4, moe.wg_s1, moe.wg_s2,
                moe.wu_q4, moe.wu_s1, moe.wu_s2,
                moe.wd_q4, moe.wd_s1, moe.wd_s2,
                scratch.active_exp, scratch.tok_offsets, scratch.tok_ids,
                scratch.tok_weights,
                scratch.moe_out_slots,
                scratch.moe_dec_ws,
                T, U_grid, shape.hidden_size, shape.moe_intermediate, stream,
                scratch.d_U_active
            );
        } else if (decode_moe_mxf4_mode == 1 && scratch.moe_dec_max_T >= T && T >= 2 && T <= 12) {
            kernels::launch_moe_nvfp4_mxf4_decode_to_slots<false>(
                X,
                moe.wg_q4, moe.wg_s1, moe.wg_s2,
                moe.wu_q4, moe.wu_s1, moe.wu_s2,
                moe.wd_q4, moe.wd_s1, moe.wd_s2,
                scratch.active_exp, scratch.tok_offsets, scratch.tok_ids,
                scratch.tok_weights,
                scratch.moe_out_slots,
                scratch.moe_dec_ws,
                T, U_grid, shape.hidden_size, shape.moe_intermediate, stream,
                scratch.d_U_active
            );
        } else {
            kernels::launch_moe_nvfp4_to_slots(
                X,
                moe.wg_q4, moe.wg_s1, moe.wg_s2,
                moe.wu_q4, moe.wu_s1, moe.wu_s2,
                moe.wd_q4, moe.wd_s1, moe.wd_s2,
                scratch.active_exp, scratch.tok_offsets, scratch.tok_ids,
                scratch.tok_weights,
                scratch.moe_mid, scratch.moe_out_slots,
                T, U_grid, shape.hidden_size, shape.moe_intermediate, stream,
                scratch.d_U_active
            );
        }
    }

    // 100% GPU-routed, CUDA-Graph-capturable MoE layer execution (ZERO host sync!)
    void run_moe_layer_gpu_routed(
        const Nvfp4ExpertBankView& moe,
        const __nv_bfloat16* X,
        __nv_bfloat16* Y,
        int T,
        int layer_idx,
        cudaStream_t stream = nullptr,
        const kernels::RouterCausalEmaArgs* ema = nullptr
    ) {
        const int K = shape.layer_top_k[layer_idx];
        const int U_grid = (T * K < shape.n_experts) ? (T * K) : shape.n_experts;
        kernels::launch_router_topk_sort(
            X, moe.w_gate, scratch.logits, scratch.raw_exp, scratch.raw_w,
            scratch.d_U_active, scratch.active_exp, scratch.tok_offsets,
            scratch.tok_ids, scratch.tok_weights, scratch.tok_slot_map,
            T, shape.hidden_size, shape.n_experts, K, stream, false, ema
        );
        kernels::launch_moe_nvfp4_grouped(
            X,
            moe.wg_q4, moe.wg_s1, moe.wg_s2,
            moe.wu_q4, moe.wu_s1, moe.wu_s2,
            moe.wd_q4, moe.wd_s1, moe.wd_s2,
            scratch.active_exp, scratch.tok_offsets, scratch.tok_ids,
            scratch.tok_weights, scratch.tok_slot_map,
            scratch.moe_mid, scratch.moe_out_slots, Y,
            T, K, U_grid, shape.hidden_size, shape.moe_intermediate, stream,
            scratch.d_U_active
        );
    }

    // Full LM Head + GPU Argmax OR Philox Top-20 Gumbel-Coupled Speculative Sampler + Equality Verifier!
    void run_head_and_verify(
        const LmHeadInt6View& head,
        const __nv_bfloat16* H_final,
        const int32_t* d_draft_tokens,
        int T,
        cudaStream_t stream = nullptr,
        const int32_t* d_pos_ids = nullptr,
        int top_k = 1,
        float temperature = 0.0f,
        float top_p = 1.0f,
        uint64_t seed = 0
    ) {
        kernels::launch_lm_head_int6_g32(H_final, head.qlo, head.qhi, head.sc, scratch.logits, T, head.V, head.H, stream);
        if (temperature > 0.0f && top_k > 1 && d_pos_ids != nullptr) {
            kernels::launch_sample_top20_gumbel_248k(
                scratch.logits, scratch.argmax_blk_val, scratch.argmax_blk_idx,
                d_pos_ids, scratch.out_tokens, T, head.V, top_k, temperature, top_p, seed, stream);
        } else {
            kernels::launch_argmax_248k(scratch.logits, scratch.argmax_blk_val, scratch.argmax_blk_idx, scratch.out_tokens, T, head.V, stream);
        }
        if (d_draft_tokens != nullptr) {
            kernels::launch_verify_greedy_spec(scratch.out_tokens, d_draft_tokens, scratch.out_tokens, scratch.out_n_accept, T, stream);
        }
    }
};

} // namespace optc
