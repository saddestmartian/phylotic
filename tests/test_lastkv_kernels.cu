// 4-Model Fleet LastKV Geometries (<256,64>, <128,0>, <128,128>, <256,0>) & Qwen4 Batched Paged-KV Unit Tests
// (`tests/test_lastkv_kernels.cu`)
//
// Coverage:
//   [CPU — always run, also runnable standalone via `--cpu-only`]
//     C1. 4-Model Flagship validation (`ModelShape::validate()`, `lastkv_effective_rope_rot_dim()`,
//         `expected_lastkv_consumer_tensors()`, `validate_lastkv_consumer_container_tensors()`)
//         for Qwen4 `<256,64>`, Flash-Next `<256,64>`, Muse `GLOBAL_NOPE` `<128,0>` (1-2 donors,
//         xhdual + DynQ/DynO), synthetic `<128,128>` full-RoPE, and Mistral 5 Nano `<256,0>`
//         (MQA Hkv=1, pure NoPE), plus negative fail-closed cases (incl. two-way map consistency).
//     C2. `build_lastkv_donor_paged_pool_config()` exact 10x batch KV pool collapse math across
//         all 5 KV formats + `DEFECT` indexer slot alignment (`sub_tensor_bytes[1]==256`, idx at 2/3)
//         + `lastkv_kv_page_sub_bytes()` precondition fail-closed checks.
//   [GPU — skipped under `--cpu-only`, run on GPU-enabled hosts]
//     G1. Flash-Next `<256, 64>` (Hq=24, Hkv=2, GQA=12) xhdual across BF16/K4V4/DEFECT.
//     G2. Muse 30B `GLOBAL_NOPE` `<128, 0>` (Hq=32, Hkv=2, pure NoPE, `qk_scale_factor=3.87`,
//         scaleless Q-norm, xhdual + DynQ/DynO R=64 across all 5 Muse D=128 KV formats + WHT-64
//         + CUDA Graph) AND `<128, 128>` full-RoPE Q-only + xhdual smoke.
//     G3. Mistral 5 Nano `<256, 0>` (Hq=16, Hkv=1 MQA, pure NoPE) populated via REAL
//         `nemochonk::nope_mqa_kv_scatter*` kernels (per-token split FP16, K8V8, unrotated K4V4,
//         144B NVFP4, 64B DEFECT Mode 0) verified via `launch_nano_lastkv_consumer_attention`
//         (sliding_1c own+donor, 1-token sparse DSA `sparse_tok_ids`, and CUDA Graph replay).
//     G4. Qwen4 Batched Paged-KV (`VmmPagedBlockPool`, num_layers=1 vs 10 -> exact 10x pool collapse)
//         at c=1, 8, 32 + `NaN`-poisoned dummy padded rows (`row_to_slot[r] = -1`), pure-donor
//         (`own_cap_pages=0`) batched mode, multi-page ring wrap (`pos=1560`, 4 logical -> 3 ring pages),
//         quantized `launch_qwen4_batch_lastkv_own_ring_scatter` across ALL 5 KV formats, and
//         CUDA Graph capture/replay!

#include "optc/lastkv_adapter.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_shape.hpp"
#include "optc/paged_kv_pool.hpp"
#include "nemochonk_ops.cuh"
#include "qsa_lastkv.cuh"

#include <cuda_bf16.h>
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
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define CHECK_CUDA(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            std::fprintf(stderr, "[FAIL] CUDA error %s at %s:%d\n",                              \
                         cudaGetErrorString(_err), __FILE__, __LINE__);                          \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

static inline float bf16_round(float x) { return __bfloat162float(__float2bfloat16(x)); }
static inline float silu_cpu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigmoid_cpu(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static inline float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12));
}

static inline void wht64_cpu_block(float* x) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
}

// ============================================================================
// CPU Test C1: 4-Model Flagship Geometry & Adapter Tensor Contract Validation
// ============================================================================
void test_cpu_4model_fleet_contracts() {
    auto configure_lastkv = [](optc::ModelShape s,
                               std::vector<int> donors,
                               bool xhdual, bool use_dyn, int rank,
                               optc::LastKvPrevChunkMode mode, int chunk, int sink) {
        s.lastkv.enabled = true;
        s.lastkv.chunk_size = chunk;
        s.lastkv.sink_tokens = sink;
        s.lastkv.prev_chunk_mode = mode;
        s.lastkv.keep_own_indexer = (s.idx_n_heads > 0);
        s.lastkv.use_cross_head_dual_donor = xhdual;
        s.lastkv.use_dyn_adapter = use_dyn;
        s.lastkv.dyn_rank = rank;
        s.lastkv.donor_layers = donors;
        s.lastkv.consumer_layers.clear();
        s.lastkv.consumer_to_donor.fill(-1);
        for (int i = 0; i < s.n_layers; ++i) {
            const bool is_glob = (s.layer_types[i] == optc::LayerType::QSA ||
                                  s.layer_types[i] == optc::LayerType::GLOBAL_NOPE);
            if (!is_glob || s.lastkv.is_donor(i)) continue;
            int chosen = donors.back();
            for (int d : donors) {
                if (d >= i) { chosen = d; break; }
            }
            s.lastkv.consumer_layers.push_back(i);
            s.lastkv.consumer_to_donor[static_cast<size_t>(i)] = static_cast<int8_t>(chosen);
        }
        return s;
    };

    // 1) Qwen4 35B (<256, 64>, 10 QSA -> 1 donor [27], xhdual + DynQ/O R=128)
    auto q4 = configure_lastkv(optc::ModelShape::qwen4_35b_a3b(true), {27}, true, true, 128,
                               optc::LastKvPrevChunkMode::SLIDING_1C, 2048, 1024);
    q4.validate();
    CHECK_TRUE(q4.num_donor_global_attn_layers() == 1, "Qwen4 LastKV has 1 donor");
    CHECK_TRUE(q4.lastkv_effective_rope_rot_dim() == 64, "Qwen4 effective rope_rot_dim == 64");
    auto q4_sp = optc::expected_lastkv_consumer_tensors(q4, 3);
    CHECK_TRUE(q4_sp.size() == 12, "Qwen4 xhdual+dyn has 10 required + 2 optional alpha specs");

    // 2) Flash-Next 125B (<256, 64>, 12 QSA -> 2 donors [23, 47], xhdual + DynQ/O R=64)
    auto fn = configure_lastkv(optc::ModelShape::flash_next_125b(), {23, 47}, true, true, 64,
                               optc::LastKvPrevChunkMode::SLIDING_1C, 2048, 1024);
    fn.validate();
    CHECK_TRUE(fn.num_donor_global_attn_layers() == 2, "Flash-Next LastKV has 2 donors");
    CHECK_TRUE(fn.lastkv.donor_of(3) == 23 && fn.lastkv.donor_of(31) == 47, "Flash-Next multi-donor routing");

    // 3) Muse 30B (<128, 0>, 13 GLOBAL_NOPE -> 2 donors [23, 47], pure NoPE -> xhdual + DynQ/DynO!)
    auto muse = configure_lastkv(optc::ModelShape::muse_glimmer_30b(), {23, 47}, true, true, 64,
                                 optc::LastKvPrevChunkMode::SLIDING_1C, 2048, 1024);
    muse.validate();
    CHECK_TRUE(muse.num_donor_global_attn_layers() == 2, "Muse LastKV has 2 donors");
    CHECK_TRUE(muse.lastkv_effective_rope_rot_dim() == 0, "Muse GLOBAL_NOPE effective rope_rot_dim == 0");
    {
        const auto mspec = optc::LastKvGeometrySpec::from_model_shape(muse);
        CHECK_TRUE(mspec.head_dim == 128 && mspec.rope_rot == 0 && mspec.nope_dim == 128,
                   "Muse LastKvGeometrySpec must resolve to <128, 0> (nope_dim=128)");
    }
    auto muse_sp = optc::expected_lastkv_consumer_tensors(muse, 3);
    bool muse_has_nope = false, muse_has_rope = false, muse_has_dyn = false;
    for (const auto& sp : muse_sp) {
        if (sp.name.find("mk_nope") != std::string::npos) {
            muse_has_nope = true;
            CHECK_TRUE(sp.nbytes == 2 * 128 * 256 * 2, "Muse <128,0> mk_nope shape [2,128,256] BF16");
        }
        if (sp.name.find("mk_rope_a") != std::string::npos) muse_has_rope = true;
        if (sp.name.find("dynq_w1") != std::string::npos) {
            muse_has_dyn = true;
            CHECK_TRUE(sp.nbytes == 32 * 128 * 64 * 2, "Muse <128,0> dynq_w1 shape [32,128,64] BF16");
        }
    }
    CHECK_TRUE(muse_has_nope && !muse_has_rope && muse_has_dyn,
               "Muse GLOBAL_NOPE <128,0> xhdual+Dyn uses mk_nope + DynQ/DynO with 0 mk_rope_a/b");

    // 3b) Synthetic <128, 128> Full-RoPE QSA geometry (LayerType::QSA, rope_rot=128 -> nope=0)
    auto rope128 = q4;
    rope128.qsa_head_dim = 128;
    rope128.rope_rot_dim = 128;
    rope128.lastkv.use_dyn_adapter = false;
    rope128.lastkv.dyn_rank = 0;
    rope128.validate();
    CHECK_TRUE(rope128.lastkv_effective_rope_rot_dim() == 128, "Full-RoPE QSA <128,128> effective rope_rot_dim == 128");
    {
        auto r128_sp = optc::expected_lastkv_consumer_tensors(rope128, 3);
        bool has_n = false, has_r = false;
        for (const auto& sp : r128_sp) {
            if (sp.name.find("mk_nope") != std::string::npos) has_n = true;
            if (sp.name.find("mk_rope_a") != std::string::npos) {
                has_r = true;
                CHECK_TRUE(sp.nbytes == 2 * 2 * 64 * sizeof(float), "Full-RoPE <128,128> mk_rope_a [2,2,64] FP32");
            }
        }
        CHECK_TRUE(!has_n && has_r, "Full-RoPE <128,128> xhdual uses RoPE-only rotation with 0 mk_nope");
    }

    // 4) Mistral 5 Nano 95B (<256, 0>, 8 QSA -> 1 donor [27], MQA Hkv=1, pure NoPE per-head)
    auto nano = configure_lastkv(optc::ModelShape::nemochonk_nano_95b(), {27}, false, false, 0,
                                 optc::LastKvPrevChunkMode::SLIDING_1C_BLEND_1C, 2048, 1024);
    nano.validate();
    CHECK_TRUE(nano.num_donor_global_attn_layers() == 1, "Nano LastKV has 1 donor");
    auto nano_sp = optc::expected_lastkv_consumer_tensors(nano, 3);
    CHECK_TRUE(nano_sp.size() == 4, "Nano per-head blend has mk_nope, mv, alpha_k, alpha_v");
    CHECK_TRUE(nano_sp[0].nbytes == 1 * 256 * 256 * 2, "Nano MQA mk_nope [1,256,256] BF16");

    // Validate container tensor checker round-trip + fail-closed mismatch
    std::unordered_map<std::string, size_t> mock_store;
    for (const auto& sp : nano_sp) mock_store[sp.name] = sp.nbytes;
    optc::validate_lastkv_consumer_container_tensors(
        nano, 3,
        [&](const std::string& k) { return mock_store.count(k) > 0; },
        [&](const std::string& k) { return mock_store.at(k); });

    mock_store[nano_sp[0].name] -= 2; // Corrupt byte size
    bool threw_bad_size = false;
    try {
        optc::validate_lastkv_consumer_container_tensors(
            nano, 3,
            [&](const std::string& k) { return mock_store.count(k) > 0; },
            [&](const std::string& k) { return mock_store.at(k); });
    } catch (const std::runtime_error&) {
        threw_bad_size = true;
    }
    CHECK_TRUE(threw_bad_size, "Corrupted LastKV tensor byte size must fail closed");

    // Negative validations
    auto expect_invalid = [](const optc::ModelShape& bad, const char* msg) {
        bool threw = false;
        try { bad.validate(); } catch (const std::invalid_argument&) { threw = true; }
        CHECK_TRUE(threw, msg);
    };
    {
        auto b = rope128;
        b.lastkv.use_dyn_adapter = true;
        b.lastkv.dyn_rank = 64;
        expect_invalid(b, "Full-RoPE <128,128> use_dyn_adapter must be rejected (nope_dim==0)");
    }
    {
        auto b = nano;
        b.lastkv.use_cross_head_dual_donor = true;
        expect_invalid(b, "Nano Hkv=1 xhdual must be rejected");
    }
    {
        auto b = q4;
        b.qsa_head_dim = 128; // (128, 64) invalid
        expect_invalid(b, "Unsupported (128,64) tuple must be rejected");
    }
    {
        // Two-way consistency: consumer_to_donor contains a layer missing from consumer_layers
        auto b = q4;
        b.lastkv.consumer_layers.pop_back();
        expect_invalid(b, "consumer_layers missing entry from dom(consumer_to_donor) must be rejected");
    }
    {
        // Two-way consistency: consumer_layers contains a layer with consumer_to_donor[c] == -1
        auto b = q4;
        b.lastkv.consumer_to_donor[static_cast<size_t>(b.lastkv.consumer_layers.back())] = -1;
        expect_invalid(b, "consumer_layers entry with consumer_to_donor == -1 must be rejected");
    }
    {
        // Mixed QSA + GLOBAL_NOPE donors must be rejected
        auto b = muse;
        b.idx_head_dim = 128;
        b.layer_types[23] = optc::LayerType::QSA; // donor 23 QSA, donor 47 GLOBAL_NOPE
        expect_invalid(b, "Mixed QSA and GLOBAL_NOPE donors must be rejected");
    }

    // Metadata v2 JSON round-trip on all 4 flagships
    for (const auto& ms : {q4, fn, muse, nano}) {
        const std::string j = optc::serialize_model_shape_v2_json(ms);
        const auto parsed = optc::parse_jane_metadata(j);
        CHECK_TRUE(parsed.shape.lastkv.enabled, "v2 metadata round-trip enabled");
        CHECK_TRUE(parsed.shape.lastkv.donor_layers == ms.lastkv.donor_layers, "v2 metadata donors round-trip");
        CHECK_TRUE(parsed.shape.lastkv.consumer_layers == ms.lastkv.consumer_layers, "v2 metadata consumers round-trip");
        CHECK_TRUE(parsed.shape.lastkv_effective_rope_rot_dim() == ms.lastkv_effective_rope_rot_dim(),
                   "v2 metadata effective rope_rot_dim round-trip");
    }
    std::printf("[PASS] Test C1: 4-Model Flagship LastKV contracts (incl. Muse <128,0>, two-way map, v2 metadata) OK\n");
}

// ============================================================================
// CPU Test C2: Donor-Only Batched Paged-KV Pool Config (10x Collapse + Indexer Slot Alignment)
// ============================================================================
void test_cpu_batched_pool_collapse_math() {
    auto q4_std = optc::ModelShape::qwen4_35b_a3b(true);
    auto q4_lkv = q4_std;
    q4_lkv.lastkv.enabled = true;
    q4_lkv.lastkv.chunk_size = 2048;
    q4_lkv.lastkv.sink_tokens = 1024;
    q4_lkv.lastkv.donor_layers = {27};
    q4_lkv.lastkv.consumer_layers = {3, 7, 11, 15, 19, 23, 31, 35, 39};
    for (int c : q4_lkv.lastkv.consumer_layers) q4_lkv.lastkv.consumer_to_donor[static_cast<size_t>(c)] = 27;

    for (auto kind : {optc::q4_lastkv::LastKvStorageKind::BF16,
                      optc::q4_lastkv::LastKvStorageKind::K8V8,
                      optc::q4_lastkv::LastKvStorageKind::K4V4,
                      optc::q4_lastkv::LastKvStorageKind::NVFP4,
                      optc::q4_lastkv::LastKvStorageKind::DEFECT}) {
        auto cfg_std = optc::build_lastkv_donor_paged_pool_config(q4_std, kind, 64, 512, 1024);
        auto cfg_lkv = optc::build_lastkv_donor_paged_pool_config(q4_lkv, kind, 64, 512, 1024);
        CHECK_TRUE(cfg_std.num_layers == 10 && cfg_lkv.num_layers == 1,
                   "Qwen4 batched donor pool must shrink from 10 layers to 1 layer (10x!)");
        CHECK_TRUE(cfg_std.sub_tensor_bytes[0] == cfg_lkv.sub_tensor_bytes[0],
                   "Per-layer sub-tensor geometry must match");
    }

    // Verify DEFECT with indexer subtensors preserves fixed slots 2 (idx_k) and 3 (idx_sc)!
    auto cfg_def_idx = optc::build_lastkv_donor_paged_pool_config(
        q4_lkv, optc::q4_lastkv::LastKvStorageKind::DEFECT, 64, 512, 1024, 0,
        /*include_indexer_subtensors=*/true, /*force_single_slab=*/true);
    CHECK_TRUE(cfg_def_idx.num_sub_tensors == 4, "DEFECT+indexer must keep 4 subtensors (slots 0,1,2,3)");
    CHECK_TRUE(cfg_def_idx.sub_tensor_bytes[1] == 256, "DEFECT+indexer must reserve 256B placeholder at slot 1");
    CHECK_TRUE(cfg_def_idx.sub_tensor_bytes[2] > 0 && cfg_def_idx.sub_tensor_bytes[3] > 0,
               "DEFECT+indexer must place idx_k at slot 2 and idx_sc at slot 3");

    // Precondition fail-closed checks on lastkv_kv_page_sub_bytes
    size_t s0 = 0, s1 = 0;
    auto expect_sub_invalid = [&](int hd, int hkv, int pt, const char* msg) {
        bool threw = false;
        try {
            optc::lastkv_kv_page_sub_bytes(optc::q4_lastkv::LastKvStorageKind::BF16, hd, hkv, pt, s0, s1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK_TRUE(threw, msg);
    };
    expect_sub_invalid(256, 2, 256, "page_tokens != 512 must fail closed");
    expect_sub_invalid(64, 2, 512, "head_dim not in {128,256} must fail closed");
    expect_sub_invalid(256, 0, 512, "kv_heads <= 0 must fail closed");

    std::printf("[PASS] Test C2: Donor-only VmmPagedBlockPool 10x reduction + DEFECT indexer slot alignment + preconditions OK\n");
}

// ============================================================================
// GPU Reference Quantizers for D=256 and D=128 (all 5 KV formats!)
// ============================================================================
template <int D>
__global__ void scatter_bf16_page_kernel(
    const __nv_bfloat16* K_in, const __nv_bfloat16* V_in,
    __nv_bfloat16* K_pages, __nv_bfloat16* V_pages,
    const int32_t* page_tbl, int N_tok, int Hkv
) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (t >= N_tok || h >= Hkv || d >= D) return;
    const int pp = page_tbl[t >> 9];
    const size_t dst = ((static_cast<size_t>(pp) * Hkv + h) * 512ULL + (t & 511)) * D + d;
    const size_t src = (static_cast<size_t>(t) * Hkv + h) * D + d;
    K_pages[dst] = K_in[src];
    V_pages[dst] = V_in[src];
}

__global__ void quantize_kv_d256_all4_kernel(
    const __nv_bfloat16* K_in, const __nv_bfloat16* V_in,
    uint32_t* kv_k8, float* sc_k8,
    uint32_t* kv_k4, float* sc_k4,
    uint32_t* kv_nv, float* sc_nv,
    uint32_t* kv_def,
    const int32_t* page_tbl, int N_tok, int Hkv
) {
    const int blk = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (h >= Hkv || blk * 4 >= N_tok) return;
    const int base_pos = blk * 4;
    const int pp = page_tbl[base_pos >> 9];
    const size_t blk_idx = (static_cast<size_t>(pp) * Hkv + h) * 128ULL + ((base_pos >> 2) & 127);

    int8_t v_i8_4[4][8];
    for (int sub = 0; sub < 4; ++sub) {
        const int pos = base_pos + sub;
        float kf[8] = {}, vf[8] = {};
        if (pos < N_tok) {
            const size_t src = (static_cast<size_t>(pos) * Hkv + h) * 256ULL + lane * 8;
            for (int c = 0; c < 8; ++c) { kf[c] = __bfloat162float(K_in[src + c]); vf[c] = __bfloat162float(V_in[src + c]); }
        }
        // K8V8
        {
            float ka = 0.0f, va = 0.0f;
            for (int c = 0; c < 8; ++c) { ka = fmaxf(ka, fabsf(kf[c])); va = fmaxf(va, fabsf(vf[c])); }
            for (int o = 16; o > 0; o >>= 1) {
                ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
                va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
            }
            const float ksc = fmaxf(ka / 127.0f, 1e-8f), vsc = fmaxf(va / 127.0f, 1e-8f);
            if (lane == 0) { sc_k8[blk_idx * 8 + sub] = ksc; sc_k8[blk_idx * 8 + 4 + sub] = vsc; }
            uint32_t w0 = 0u, w1 = 0u;
            for (int c = 0; c < 4; ++c) {
                w0 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(kf[c] / ksc))) & 0xFF) << (c * 8));
                w1 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(kf[c + 4] / ksc))) & 0xFF) << (c * 8));
            }
            kv_k8[blk_idx * 512 + sub * 64 + lane * 2 + 0] = w0;
            kv_k8[blk_idx * 512 + sub * 64 + lane * 2 + 1] = w1;
            for (int c = 0; c < 8; ++c) v_i8_4[sub][c] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[c] / vsc))));
        }
        // K4V4 (H256)
        {
            float kr[8], vr[8];
            for (int c = 0; c < 8; ++c) { kr[c] = kf[c]; vr[c] = vf[c]; }
            optc::kernels::qsa_k4v4_detail::wht256_warp_8(kr, lane, 1.0f);
            optc::kernels::qsa_k4v4_detail::wht256_warp_8(vr, lane, 1.0f);
            const float ksc = optc::kernels::qsa_k4v4_detail::compute_k4v4_scale_warp_8(kr);
            const float vsc = optc::kernels::qsa_k4v4_detail::compute_k4v4_scale_warp_8(vr);
            if (lane == 0) { sc_k4[blk_idx * 8 + sub] = ksc; sc_k4[blk_idx * 8 + 4 + sub] = vsc; }
            kv_k4[blk_idx * 256 + sub * 32 + lane]       = optc::kernels::qsa_k4v4_detail::pack8_s4_interleaved(kr, 1.0f / ksc);
            kv_k4[blk_idx * 256 + 128 + sub * 32 + lane] = optc::kernels::qsa_k4v4_detail::pack8_s4_interleaved(vr, 1.0f / vsc);
        }
        // NVFP4
        {
            float ka = 0.0f, va = 0.0f;
            for (int c = 0; c < 8; ++c) { ka = fmaxf(ka, fabsf(kf[c])); va = fmaxf(va, fabsf(vf[c])); }
            float ka16 = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 1));
            float va16 = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 1));
            float kat = ka16, vat = va16;
            for (int o = 16; o > 0; o >>= 1) {
                kat = fmaxf(kat, __shfl_xor_sync(0xffffffffu, kat, o));
                vat = fmaxf(vat, __shfl_xor_sync(0xffffffffu, vat, o));
            }
            const float ks2 = fmaxf(kat / (6.0f * 448.0f), 1e-12f), vs2 = fmaxf(vat / (6.0f * 448.0f), 1e-12f);
            if (lane == 0) { sc_nv[blk_idx * 8 + sub] = ks2; sc_nv[blk_idx * 8 + 4 + sub] = vs2; }
            const uint8_t ks1_b = optc::kernels::qsa_nvfp4::detail::f32_to_e4m3fn_rn(fmaxf(ka16 / (6.0f * ks2), 1e-6f));
            const uint8_t vs1_b = optc::kernels::qsa_nvfp4::detail::f32_to_e4m3fn_rn(fmaxf(va16 / (6.0f * vs2), 1e-6f));
            const float ke = fmaxf(optc::kernels::qsa_nvfp4::detail::e4m3fn_to_f32(ks1_b) * ks2, 1e-12f);
            const float ve = fmaxf(optc::kernels::qsa_nvfp4::detail::e4m3fn_to_f32(vs1_b) * vs2, 1e-12f);
            kv_nv[blk_idx * 288 + sub * 32 + lane]       = optc::kernels::qsa_nvfp4::detail::pack8_e2m1_u32(kf, 1.0f / ke);
            kv_nv[blk_idx * 288 + 128 + sub * 32 + lane] = optc::kernels::qsa_nvfp4::detail::pack8_e2m1_u32(vf, 1.0f / ve);
            const uint32_t kb = ks1_b, vb = vs1_b;
            const uint32_t kb1 = __shfl_xor_sync(0xffffffffu, kb, 2), kb2 = __shfl_xor_sync(0xffffffffu, kb, 4), kb3 = __shfl_xor_sync(0xffffffffu, kb, 6);
            const uint32_t vb1 = __shfl_xor_sync(0xffffffffu, vb, 2), vb2 = __shfl_xor_sync(0xffffffffu, vb, 4), vb3 = __shfl_xor_sync(0xffffffffu, vb, 6);
            if ((lane & 7) == 0) {
                kv_nv[blk_idx * 288 + 256 + sub * 4 + (lane >> 3)] = kb | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
                kv_nv[blk_idx * 288 + 272 + sub * 4 + (lane >> 3)] = vb | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
            }
        }
        // DEFECT Mode 0
        {
            float kr[8], vr[8];
            for (int c = 0; c < 8; ++c) { kr[c] = kf[c]; vr[c] = vf[c]; }
            optc::kernels::qsa_defect::detail::apply_rademacher_8(kr, lane * 8);
            optc::kernels::qsa_defect::detail::wht128_half_warp_8(kr, lane, 1.0f);
            optc::kernels::qsa_defect::detail::apply_rademacher_8(vr, lane * 8);
            optc::kernels::qsa_defect::detail::wht128_half_warp_8(vr, lane, 1.0f);
            const float krms = optc::kernels::qsa_defect::detail::compute_rms_half128(kr);
            const float vrms = optc::kernels::qsa_defect::detail::compute_rms_half128(vr);
            const float krms_hi = __shfl_sync(0xffffffffu, krms, 16);
            const float vrms_hi = __shfl_sync(0xffffffffu, vrms, 16);
            if (lane == 0) {
                kv_def[blk_idx * 136 + 128 + sub * 2 + 0] = optc::kernels::qsa_defect::detail::pack_f2_half2_u32(krms, krms_hi);
                kv_def[blk_idx * 136 + 128 + sub * 2 + 1] = optc::kernels::qsa_defect::detail::pack_f2_half2_u32(vrms, vrms_hi);
            }
            optc::kernels::qsa_defect::detail::store_warp_u16_as_u32x16(
                kv_def + blk_idx * 136 + sub * 16, optc::kernels::qsa_defect::detail::pack8_lm2(kr, 1.0f / krms), lane);
            optc::kernels::qsa_defect::detail::store_warp_u16_as_u32x16(
                kv_def + blk_idx * 136 + 64 + sub * 16, optc::kernels::qsa_defect::detail::pack8_lm2(vr, 1.0f / vrms), lane);
        }
    }
    for (int c = 0; c < 8; ++c) {
        kv_k8[blk_idx * 512 + 256 + lane * 8 + c] =
            (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[0][c])) << 0)
          | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[1][c])) << 8)
          | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[2][c])) << 16)
          | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[3][c])) << 24);
    }
}

__global__ void quantize_kv_d128_all4_kernel(
    const __nv_bfloat16* K_in, const __nv_bfloat16* V_in,
    uint32_t* kv_k8, float* sc_k8,
    uint32_t* kv_k4, float* sc_k4,
    uint32_t* kv_nv, float* sc_nv,
    uint32_t* kv_def,
    const int32_t* page_tbl, int N_tok, int Hkv
) {
    const int blk = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (h >= Hkv || blk * 4 >= N_tok) return;
    const int base_pos = blk * 4;
    const int pp = page_tbl[base_pos >> 9];
    const size_t blk_idx = (static_cast<size_t>(pp) * Hkv + h) * 128ULL + ((base_pos >> 2) & 127);

    int8_t v_i8_4[4][4];
    for (int sub = 0; sub < 4; ++sub) {
        const int pos = base_pos + sub;
        float kf[4] = {}, vf[4] = {};
        if (pos < N_tok) {
            const size_t src = (static_cast<size_t>(pos) * Hkv + h) * 128ULL + lane * 4;
            for (int c = 0; c < 4; ++c) { kf[c] = __bfloat162float(K_in[src + c]); vf[c] = __bfloat162float(V_in[src + c]); }
        }
        // K8V8 (1024 B/blk = 256 u32)
        {
            float ka = 0.0f, va = 0.0f;
            for (int c = 0; c < 4; ++c) { ka = fmaxf(ka, fabsf(kf[c])); va = fmaxf(va, fabsf(vf[c])); }
            for (int o = 16; o > 0; o >>= 1) {
                ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
                va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
            }
            const float ksc = fmaxf(ka / 127.0f, 1e-8f), vsc = fmaxf(va / 127.0f, 1e-8f);
            if (lane == 0) { sc_k8[blk_idx * 8 + sub] = ksc; sc_k8[blk_idx * 8 + 4 + sub] = vsc; }
            uint32_t w = 0u;
            for (int c = 0; c < 4; ++c) {
                w |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(kf[c] / ksc))) & 0xFF) << (c * 8));
                v_i8_4[sub][c] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[c] / vsc))));
            }
            kv_k8[blk_idx * 256 + sub * 32 + lane] = w;
        }
        // K4V4 (Muse H128, 512 B/blk = 128 u32 = 256 u16)
        {
            float kr[4] = {kf[0], kf[1], kf[2], kf[3]}, vr[4] = {vf[0], vf[1], vf[2], vf[3]};
            optc::kernels::qsa_lastkv::detail::wht128_warp_4(kr, lane, 1.0f);
            optc::kernels::qsa_lastkv::detail::wht128_warp_4(vr, lane, 1.0f);
            float ka = 0.0f, va = 0.0f, ks2 = 0.0f, vs2 = 0.0f;
            for (int c = 0; c < 4; ++c) {
                ka = fmaxf(ka, fabsf(kr[c])); ks2 = fmaf(kr[c], kr[c], ks2);
                va = fmaxf(va, fabsf(vr[c])); vs2 = fmaf(vr[c], vr[c], vs2);
            }
            for (int o = 16; o > 0; o >>= 1) {
                ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o)); ks2 += __shfl_xor_sync(0xffffffffu, ks2, o);
                va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o)); vs2 += __shfl_xor_sync(0xffffffffu, vs2, o);
            }
            const float krms = sqrtf(ks2 / 128.0f), vrms = sqrtf(vs2 / 128.0f);
            const float ksc = fmaxf(((ka <= 4.0f * krms) ? fminf(ka, 2.55f * krms) : ka) / 7.0f, 1e-12f);
            const float vsc = fmaxf(((va <= 4.0f * vrms) ? fminf(va, 2.55f * vrms) : va) / 7.0f, 1e-12f);
            if (lane == 0) { sc_k4[blk_idx * 8 + sub] = ksc; sc_k4[blk_idx * 8 + 4 + sub] = vsc; }
            auto pack4 = [](const float (&x)[4], float inv_s) -> uint16_t {
                uint32_t p = 0u;
                for (int c = 0; c < 4; ++c) p |= (static_cast<uint32_t>(max(-7, min(7, __float2int_rn(x[c] * inv_s))) + 8) << (4 * c));
                return static_cast<uint16_t>(p);
            };
            uint16_t* u16p = reinterpret_cast<uint16_t*>(kv_k4 + blk_idx * 128);
            u16p[sub * 32 + lane]       = pack4(kr, 1.0f / ksc);
            u16p[128 + sub * 32 + lane] = pack4(vr, 1.0f / vsc);
        }
        // NVFP4 (Muse unit-scale Block-16, 512 B/blk + 64 B E4M3FN)
        {
            float ka = 0.0f, va = 0.0f;
            for (int c = 0; c < 4; ++c) { ka = fmaxf(ka, fabsf(kf[c])); va = fmaxf(va, fabsf(vf[c])); }
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 1));
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 2));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 1));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 2));
            const uint8_t ks_b = optc::kernels::qsa_nvfp4::detail::f32_to_e4m3fn_rn(fminf(fmaxf(ka / 6.0f, 0.001953125f), 448.0f));
            const uint8_t vs_b = optc::kernels::qsa_nvfp4::detail::f32_to_e4m3fn_rn(fminf(fmaxf(va / 6.0f, 0.001953125f), 448.0f));
            const float ksc = optc::kernels::qsa_nvfp4::detail::e4m3fn_to_f32(ks_b);
            const float vsc = optc::kernels::qsa_nvfp4::detail::e4m3fn_to_f32(vs_b);
            auto pack4_fp4 = [](const float (&x)[4], float inv_s) -> uint16_t {
                uint32_t p = 0u;
                for (int c = 0; c < 4; ++c) p |= (optc::kernels::qsa_nvfp4::detail::quant_e2m1_nib_rtne_sw(x[c] * inv_s) << (4 * c));
                return static_cast<uint16_t>(p);
            };
            uint16_t* u16p = reinterpret_cast<uint16_t*>(kv_nv + blk_idx * 128);
            u16p[sub * 32 + lane]       = pack4_fp4(kf, 1.0f / ksc);
            u16p[128 + sub * 32 + lane] = pack4_fp4(vf, 1.0f / vsc);
            if ((lane & 3) == 0) {
                uint8_t* scb = reinterpret_cast<uint8_t*>(sc_nv + blk_idx * 16);
                scb[sub * 8 + (lane >> 2)]      = ks_b;
                scb[32 + sub * 8 + (lane >> 2)] = vs_b;
            }
        }
        // DEFECT Mode 0 (D=128: H128*D128 LM2, 272 B/blk = 68 u32)
        {
            float kr[4] = {kf[0], kf[1], kf[2], kf[3]}, vr[4] = {vf[0], vf[1], vf[2], vf[3]};
            optc::kernels::qsa_lastkv::detail::apply_rademacher_4(kr, lane * 4);
            optc::kernels::qsa_lastkv::detail::wht128_warp_4(kr, lane, 1.0f);
            optc::kernels::qsa_lastkv::detail::apply_rademacher_4(vr, lane * 4);
            optc::kernels::qsa_lastkv::detail::wht128_warp_4(vr, lane, 1.0f);
            float kss = 0.0f, vss = 0.0f;
            for (int c = 0; c < 4; ++c) { kss = fmaf(kr[c], kr[c], kss); vss = fmaf(vr[c], vr[c], vss); }
            for (int o = 16; o > 0; o >>= 1) {
                kss += __shfl_xor_sync(0xffffffffu, kss, o);
                vss += __shfl_xor_sync(0xffffffffu, vss, o);
            }
            const float krms = fminf(fmaxf(sqrtf(kss / 128.0f), 1e-6f), 43000.0f);
            const float vrms = fminf(fmaxf(sqrtf(vss / 128.0f), 1e-6f), 43000.0f);
            if (lane == 0) kv_def[blk_idx * 68 + 64 + sub] = optc::kernels::qsa_defect::detail::pack_f2_half2_u32(krms, vrms);
            auto enc4 = [](const float (&x)[4], float inv_s) -> uint32_t {
                uint32_t code = 0u;
                for (int c = 0; c < 4; ++c) {
                    const float z = x[c] * inv_s;
                    code |= (((z >= 0.0f ? 2u : 0u) | (fabsf(z) >= optc::kernels::qsa_defect::detail::kLm2Thresh ? 1u : 0u)) << (2 * c));
                }
                return code;
            };
            const uint32_t kb = enc4(kr, 1.0f / krms), vb = enc4(vr, 1.0f / vrms);
            const uint32_t kb1 = __shfl_xor_sync(0xffffffffu, kb, 1), kb2 = __shfl_xor_sync(0xffffffffu, kb, 2), kb3 = __shfl_xor_sync(0xffffffffu, kb, 3);
            const uint32_t vb1 = __shfl_xor_sync(0xffffffffu, vb, 1), vb2 = __shfl_xor_sync(0xffffffffu, vb, 2), vb3 = __shfl_xor_sync(0xffffffffu, vb, 3);
            if ((lane & 3) == 0) {
                kv_def[blk_idx * 68 + sub * 8 + (lane >> 2)]      = kb | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
                kv_def[blk_idx * 68 + 32 + sub * 8 + (lane >> 2)] = vb | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
            }
        }
    }
    for (int c = 0; c < 4; ++c) {
        kv_k8[blk_idx * 256 + 128 + lane * 4 + c] =
            (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[0][c])) << 0)
          | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[1][c])) << 8)
          | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[2][c])) << 16)
          | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[3][c])) << 24);
    }
}

// Scatter 1 slot's KV into VmmPagedBlockPool (layer 0) in any of the 5 formats (supports multi-page N_tok!)
__global__ void scatter_slot_donor_into_pool_kernel(
    const __nv_bfloat16* K_in, const __nv_bfloat16* V_in,
    optc::kernels::qsa_lastkv::LastKvBatchPagedPoolDesc pool,
    int slot_id, int N_tok, int Hkv
) {
    const int blk = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (h >= Hkv || blk * 4 >= N_tok) return;
    const int base_pos = blk * 4;
    const int lp = base_pos >> 9;
    const int b_in_p = (base_pos >> 2) & 127;
    const int32_t pp = pool.lookup_page(slot_id, lp);
    if (pp < 0) return;
    uint8_t* sub0 = const_cast<uint8_t*>(pool.page_sub0(pp));
    uint8_t* sub1 = const_cast<uint8_t*>(pool.page_sub1(pp));
    const size_t blk_in_page = static_cast<size_t>(h) * 128ULL + static_cast<size_t>(b_in_p);

    int8_t v_i8_4[4][8];
    for (int sub = 0; sub < 4; ++sub) {
        const int pos = base_pos + sub;
        float kf[8] = {}, vf[8] = {};
        if (pos < N_tok) {
            const size_t src = (static_cast<size_t>(pos) * Hkv + h) * 256ULL + lane * 8;
            for (int c = 0; c < 8; ++c) { kf[c] = __bfloat162float(K_in[src + c]); vf[c] = __bfloat162float(V_in[src + c]); }
        }
        if (pool.kind == optc::kernels::qsa_lastkv::LastKvStorageKind::BF16) {
            if (pos < N_tok) {
                const int tp = pos & 511;
                const size_t off = (static_cast<size_t>(h) * 512ULL + tp) * 256ULL + lane * 8;
                auto* kp = reinterpret_cast<__nv_bfloat16*>(sub0) + off;
                auto* vp = reinterpret_cast<__nv_bfloat16*>(sub1) + off;
                for (int c = 0; c < 8; ++c) { kp[c] = __float2bfloat16(kf[c]); vp[c] = __float2bfloat16(vf[c]); }
            }
        } else if (pool.kind == optc::kernels::qsa_lastkv::LastKvStorageKind::K8V8) {
            float ka = 0.0f, va = 0.0f;
            for (int c = 0; c < 8; ++c) { ka = fmaxf(ka, fabsf(kf[c])); va = fmaxf(va, fabsf(vf[c])); }
            for (int o = 16; o > 0; o >>= 1) {
                ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
                va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
            }
            const float ksc = fmaxf(ka / 127.0f, 1e-8f), vsc = fmaxf(va / 127.0f, 1e-8f);
            auto* bptr = reinterpret_cast<uint32_t*>(sub0) + blk_in_page * 512ULL;
            auto* sptr = reinterpret_cast<float*>(sub1) + blk_in_page * 8ULL;
            if (lane == 0) { sptr[sub] = ksc; sptr[4 + sub] = vsc; }
            uint32_t w0 = 0u, w1 = 0u;
            for (int c = 0; c < 4; ++c) {
                w0 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(kf[c] / ksc))) & 0xFF) << (c * 8));
                w1 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(kf[c + 4] / ksc))) & 0xFF) << (c * 8));
            }
            bptr[sub * 64 + lane * 2 + 0] = w0;
            bptr[sub * 64 + lane * 2 + 1] = w1;
            for (int c = 0; c < 8; ++c) v_i8_4[sub][c] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[c] / vsc))));
        } else if (pool.kind == optc::kernels::qsa_lastkv::LastKvStorageKind::K4V4) {
            optc::kernels::qsa_k4v4_detail::wht256_warp_8(kf, lane, 1.0f);
            optc::kernels::qsa_k4v4_detail::wht256_warp_8(vf, lane, 1.0f);
            const float ksc = optc::kernels::qsa_k4v4_detail::compute_k4v4_scale_warp_8(kf);
            const float vsc = optc::kernels::qsa_k4v4_detail::compute_k4v4_scale_warp_8(vf);
            auto* bptr = reinterpret_cast<uint32_t*>(sub0) + blk_in_page * 256ULL;
            auto* sptr = reinterpret_cast<float*>(sub1) + blk_in_page * 8ULL;
            if (lane == 0) { sptr[sub] = ksc; sptr[4 + sub] = vsc; }
            bptr[sub * 32 + lane]       = optc::kernels::qsa_k4v4_detail::pack8_s4_interleaved(kf, 1.0f / ksc);
            bptr[128 + sub * 32 + lane] = optc::kernels::qsa_k4v4_detail::pack8_s4_interleaved(vf, 1.0f / vsc);
        } else if (pool.kind == optc::kernels::qsa_lastkv::LastKvStorageKind::NVFP4) {
            float ka = 0.0f, va = 0.0f;
            for (int c = 0; c < 8; ++c) { ka = fmaxf(ka, fabsf(kf[c])); va = fmaxf(va, fabsf(vf[c])); }
            float ka16 = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 1));
            float va16 = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 1));
            float kat = ka16, vat = va16;
            for (int o = 16; o > 0; o >>= 1) {
                kat = fmaxf(kat, __shfl_xor_sync(0xffffffffu, kat, o));
                vat = fmaxf(vat, __shfl_xor_sync(0xffffffffu, vat, o));
            }
            const float ks2 = fmaxf(kat / (6.0f * 448.0f), 1e-12f), vs2 = fmaxf(vat / (6.0f * 448.0f), 1e-12f);
            auto* bptr = reinterpret_cast<uint32_t*>(sub0) + blk_in_page * 288ULL;
            auto* sptr = reinterpret_cast<float*>(sub1) + blk_in_page * 8ULL;
            if (lane == 0) { sptr[sub] = ks2; sptr[4 + sub] = vs2; }
            const uint8_t ks1_b = optc::kernels::qsa_nvfp4::detail::f32_to_e4m3fn_rn(fmaxf(ka16 / (6.0f * ks2), 1e-6f));
            const uint8_t vs1_b = optc::kernels::qsa_nvfp4::detail::f32_to_e4m3fn_rn(fmaxf(va16 / (6.0f * vs2), 1e-6f));
            const float ke = fmaxf(optc::kernels::qsa_nvfp4::detail::e4m3fn_to_f32(ks1_b) * ks2, 1e-12f);
            const float ve = fmaxf(optc::kernels::qsa_nvfp4::detail::e4m3fn_to_f32(vs1_b) * vs2, 1e-12f);
            bptr[sub * 32 + lane]       = optc::kernels::qsa_nvfp4::detail::pack8_e2m1_u32(kf, 1.0f / ke);
            bptr[128 + sub * 32 + lane] = optc::kernels::qsa_nvfp4::detail::pack8_e2m1_u32(vf, 1.0f / ve);
            const uint32_t kb = ks1_b, vb = vs1_b;
            const uint32_t kb1 = __shfl_xor_sync(0xffffffffu, kb, 2), kb2 = __shfl_xor_sync(0xffffffffu, kb, 4), kb3 = __shfl_xor_sync(0xffffffffu, kb, 6);
            const uint32_t vb1 = __shfl_xor_sync(0xffffffffu, vb, 2), vb2 = __shfl_xor_sync(0xffffffffu, vb, 4), vb3 = __shfl_xor_sync(0xffffffffu, vb, 6);
            if ((lane & 7) == 0) {
                bptr[256 + sub * 4 + (lane >> 3)] = kb | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
                bptr[272 + sub * 4 + (lane >> 3)] = vb | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
            }
        } else {
            optc::kernels::qsa_defect::detail::apply_rademacher_8(kf, lane * 8);
            optc::kernels::qsa_defect::detail::wht128_half_warp_8(kf, lane, 1.0f);
            optc::kernels::qsa_defect::detail::apply_rademacher_8(vf, lane * 8);
            optc::kernels::qsa_defect::detail::wht128_half_warp_8(vf, lane, 1.0f);
            const float krms = optc::kernels::qsa_defect::detail::compute_rms_half128(kf);
            const float vrms = optc::kernels::qsa_defect::detail::compute_rms_half128(vf);
            const float krms_hi = __shfl_sync(0xffffffffu, krms, 16);
            const float vrms_hi = __shfl_sync(0xffffffffu, vrms, 16);
            auto* bptr = reinterpret_cast<uint32_t*>(sub0) + blk_in_page * 136ULL;
            if (lane == 0) {
                bptr[128 + sub * 2 + 0] = optc::kernels::qsa_defect::detail::pack_f2_half2_u32(krms, krms_hi);
                bptr[128 + sub * 2 + 1] = optc::kernels::qsa_defect::detail::pack_f2_half2_u32(vrms, vrms_hi);
            }
            optc::kernels::qsa_defect::detail::store_warp_u16_as_u32x16(
                bptr + sub * 16, optc::kernels::qsa_defect::detail::pack8_lm2(kf, 1.0f / krms), lane);
            optc::kernels::qsa_defect::detail::store_warp_u16_as_u32x16(
                bptr + 64 + sub * 16, optc::kernels::qsa_defect::detail::pack8_lm2(vf, 1.0f / vrms), lane);
        }
    }
    if (pool.kind == optc::kernels::qsa_lastkv::LastKvStorageKind::K8V8) {
        auto* bptr = reinterpret_cast<uint32_t*>(sub0) + blk_in_page * 512ULL;
        for (int c = 0; c < 8; ++c) {
            bptr[256 + lane * 8 + c] =
                (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[0][c])) << 0)
              | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[1][c])) << 8)
              | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[2][c])) << 16)
              | (static_cast<uint32_t>(static_cast<uint8_t>(v_i8_4[3][c])) << 24);
        }
    }
}

// ============================================================================
// GPU Test G2: Muse 30B `GLOBAL_NOPE` <128, 0> (xhdual + DynQ/DynO R=64, all 5 Muse D=128 KV formats,
//              WHT-64, CUDA Graph) + <128, 128> Full-RoPE smoke
// ============================================================================
void test_gpu_muse_128_0_and_128_128() {
    using namespace optc::q4_lastkv;
    constexpr int D = 128, Hq = 32, Hkv = 2, G = 16, R = 64;
    const int N_tok = 64, T = 2;
    const float qk_scale = 3.87f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(2026128);
    std::normal_distribution<float> nd(0.0f, 0.25f), wnd(0.0f, 0.08f);
    auto mk_bf16 = [&](size_t n, std::normal_distribution<float>& dist, std::vector<float>& f_out) {
        f_out.resize(n);
        std::vector<__nv_bfloat16> b(n);
        for (size_t i = 0; i < n; ++i) { b[i] = __float2bfloat16(dist(rng)); f_out[i] = __bfloat162float(b[i]); }
        return b;
    };

    // 1) Muse <128, 0> scaleless Q-only pure-NoPE RMSNorm AND <128, 128> scaleless Q-only full-RoPE(128)
    {
        std::vector<float> hQG_f;
        auto hQG = mk_bf16(T * 2 * Hq * D, nd, hQG_f);
        int32_t hP[2] = {0, 1000000};
        __nv_bfloat16 *dQG, *dQo;
        int32_t* dP;
        CHECK_CUDA(cudaMalloc(&dQG, hQG.size() * 2));
        CHECK_CUDA(cudaMalloc(&dQo, T * Hq * D * 2));
        CHECK_CUDA(cudaMalloc(&dP, T * 4));
        CHECK_CUDA(cudaMemcpy(dQG, hQG.data(), hQG.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dP, hP, T * 4, cudaMemcpyHostToDevice));

        // 1a) <128, 0> scaleless pure-NoPE Q-only norm
        launch_fleet_lastkv_q_only_norm_rope(dQG, dQo, nullptr, dP, T, Hq, D, /*rope_rot=*/0, 0, 500000.0f, 1e-5f);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> got_b(T * Hq * D);
        CHECK_CUDA(cudaMemcpy(got_b.data(), dQo, got_b.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> got(got_b.size()), ref(got_b.size());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(got_b[i]);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < Hq; ++h) {
                const float* src = hQG_f.data() + t * (2 * Hq * D) + h * D;
                double ss = 0.0;
                for (int i = 0; i < D; ++i) ss += static_cast<double>(src[i]) * src[i];
                const double inv = 1.0 / std::sqrt(ss / D + 1e-5);
                for (int i = 0; i < D; ++i) ref[(t * Hq + h) * D + i] = static_cast<float>(src[i] * inv);
            }
        }
        const float cs_nope = cosine_sim(ref, got);
        CHECK_TRUE(cs_nope > 0.99995f, "Muse <128,0> scaleless Q-only pure-NoPE norm parity failed");
        std::printf("  [G2a] Muse <128,0> scaleless Q-only pure-NoPE norm cos=%.6f\n", cs_nope);

        // 1b) <128, 128> scaleless Q-only full-RoPE(128) at pos=0 & pos=1,000,000
        launch_fleet_lastkv_q_only_norm_rope(dQG, dQo, nullptr, dP, T, Hq, D, /*rope_rot=*/128, 0, 500000.0f, 1e-5f);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(got_b.data(), dQo, got_b.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(got_b[i]);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < Hq; ++h) {
                const float* src = hQG_f.data() + t * (2 * Hq * D) + h * D;
                double ss = 0.0;
                for (int i = 0; i < D; ++i) ss += static_cast<double>(src[i]) * src[i];
                const double inv = 1.0 / std::sqrt(ss / D + 1e-5);
                std::vector<double> tmp(D);
                for (int i = 0; i < D; ++i) tmp[i] = src[i] * inv;
                for (int i = 0; i < D; ++i) {
                    const int pi = (i < 64) ? i : (i - 64);
                    const double ang = static_cast<double>(hP[t]) * std::pow(500000.0, -2.0 * pi / 128.0);
                    const double cs = std::cos(ang), sn = std::sin(ang);
                    ref[(t * Hq + h) * D + i] = static_cast<float>(
                        (i < 64) ? (tmp[pi] * cs - tmp[pi + 64] * sn)
                                 : (tmp[pi + 64] * cs + tmp[pi] * sn));
                }
            }
        }
        CHECK_TRUE(cosine_sim(ref, got) > 0.99995f, "Muse <128,128> scaleless Q-only full-RoPE(128) parity failed");
        cudaFree(dQG); cudaFree(dQo); cudaFree(dP);
    }

    // 2) Muse 30B `GLOBAL_NOPE` <128, 0> xhdual + DynQ/DynO R=64 across ALL 5 Muse D=128 KV formats + WHT-64 + CUDA Graph!
    std::vector<float> hQ_f, hG_f, hKo_f, hVo_f, hKd_f, hVd_f;
    std::vector<float> mkn_f, mv_f, dq1_f, dq3_f, dq2_f, do1_f, doq_f, do2_f;
    auto hQ    = mk_bf16(T * Hq * D, nd, hQ_f);
    auto hG    = mk_bf16(T * Hq * D, nd, hG_f);
    auto hKo   = mk_bf16(N_tok * Hkv * D, nd, hKo_f);
    auto hVo   = mk_bf16(N_tok * Hkv * D, nd, hVo_f);
    auto hKd   = mk_bf16(N_tok * Hkv * D, nd, hKd_f);
    auto hVd   = mk_bf16(N_tok * Hkv * D, nd, hVd_f);
    auto mkn_b = mk_bf16(2 * D * (2 * D), wnd, mkn_f);
    auto mv_b  = mk_bf16(2 * (2 * D) * D, wnd, mv_f);
    auto dq1_b = mk_bf16(Hq * D * R, wnd, dq1_f);
    auto dq3_b = mk_bf16(Hq * D * R, wnd, dq3_f);
    auto dq2_b = mk_bf16(Hq * R * (2 * D), wnd, dq2_f);
    auto do1_b = mk_bf16(Hq * (2 * D) * R, wnd, do1_f);
    auto doq_b = mk_bf16(Hq * D * R, wnd, doq_f);
    auto do2_b = mk_bf16(Hq * R * D, wnd, do2_f);

    __nv_bfloat16 *dQ, *dG, *dKo, *dVo, *dKd, *dVd, *dMkn, *dMv, *dY;
    __nv_bfloat16 *dDq1, *dDq3, *dDq2, *dDo1, *dDoq, *dDo2;
    int32_t *dPt, *dPos;
    CHECK_CUDA(cudaMalloc(&dQ, hQ.size() * 2));     CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dG, hG.size() * 2));     CHECK_CUDA(cudaMemcpy(dG, hG.data(), hG.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dKo, hKo.size() * 2));   CHECK_CUDA(cudaMemcpy(dKo, hKo.data(), hKo.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dVo, hVo.size() * 2));   CHECK_CUDA(cudaMemcpy(dVo, hVo.data(), hVo.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dKd, hKd.size() * 2));   CHECK_CUDA(cudaMemcpy(dKd, hKd.data(), hKd.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dVd, hVd.size() * 2));   CHECK_CUDA(cudaMemcpy(dVd, hVd.data(), hVd.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dMkn, mkn_b.size() * 2));CHECK_CUDA(cudaMemcpy(dMkn, mkn_b.data(), mkn_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dMv, mv_b.size() * 2));  CHECK_CUDA(cudaMemcpy(dMv, mv_b.data(), mv_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDq1, dq1_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDq1, dq1_b.data(), dq1_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDq3, dq3_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDq3, dq3_b.data(), dq3_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDq2, dq2_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDq2, dq2_b.data(), dq2_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDo1, do1_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDo1, do1_b.data(), do1_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDoq, doq_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDoq, doq_b.data(), doq_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDo2, do2_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDo2, do2_b.data(), do2_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dY, T * Hq * D * 2));
    int32_t hPt[1] = {0}, hPos[2] = {60, 61};
    CHECK_CUDA(cudaMalloc(&dPt, 4));  CHECK_CUDA(cudaMemcpy(dPt, hPt, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dPos, 8)); CHECK_CUDA(cudaMemcpy(dPos, hPos, 8, cudaMemcpyHostToDevice));

    struct FiveD128 {
        __nv_bfloat16 *k_bf, *v_bf;
        uint32_t *k8, *k4, *nv, *def;
        float *sc_k8, *sc_k4, *sc_nv;
        void alloc() {
            CHECK_CUDA(cudaMalloc(&k_bf, Hkv * 512ULL * D * 2));
            CHECK_CUDA(cudaMalloc(&v_bf, Hkv * 512ULL * D * 2));
            CHECK_CUDA(cudaMalloc(&k8,  Hkv * 128ULL * 256 * 4)); CHECK_CUDA(cudaMalloc(&sc_k8, Hkv * 128ULL * 8 * 4));
            CHECK_CUDA(cudaMalloc(&k4,  Hkv * 128ULL * 128 * 4)); CHECK_CUDA(cudaMalloc(&sc_k4, Hkv * 128ULL * 8 * 4));
            CHECK_CUDA(cudaMalloc(&nv,  Hkv * 128ULL * 128 * 4)); CHECK_CUDA(cudaMalloc(&sc_nv, Hkv * 128ULL * 16 * 4));
            CHECK_CUDA(cudaMalloc(&def, Hkv * 128ULL * 68 * 4));
        }
        LastKvCacheView view(LastKvStorageKind kind, const int32_t* pt) const {
            LastKvCacheView cv{}; cv.kind = kind; cv.page_tbl = pt;
            if (kind == LastKvStorageKind::BF16)       { cv.bf16_k = k_bf; cv.bf16_v = v_bf; }
            else if (kind == LastKvStorageKind::K8V8)  { cv.quant_kv = k8; cv.quant_sc = sc_k8; }
            else if (kind == LastKvStorageKind::K4V4)  { cv.quant_kv = k4; cv.quant_sc = sc_k4; }
            else if (kind == LastKvStorageKind::NVFP4) { cv.quant_kv = nv; cv.quant_sc = sc_nv; }
            else                                       { cv.quant_kv = def; }
            return cv;
        }
        void free_all() {
            cudaFree(k_bf); cudaFree(v_bf); cudaFree(k8); cudaFree(sc_k8);
            cudaFree(k4); cudaFree(sc_k4); cudaFree(nv); cudaFree(sc_nv); cudaFree(def);
        }
    } own_c, don_c;
    own_c.alloc(); don_c.alloc();
    scatter_bf16_page_kernel<D><<<dim3(N_tok, Hkv), D>>>(dKo, dVo, own_c.k_bf, own_c.v_bf, dPt, N_tok, Hkv);
    scatter_bf16_page_kernel<D><<<dim3(N_tok, Hkv), D>>>(dKd, dVd, don_c.k_bf, don_c.v_bf, dPt, N_tok, Hkv);
    quantize_kv_d128_all4_kernel<<<dim3(N_tok / 4, Hkv), 32>>>(dKo, dVo, own_c.k8, own_c.sc_k8, own_c.k4, own_c.sc_k4, own_c.nv, own_c.sc_nv, own_c.def, dPt, N_tok, Hkv);
    quantize_kv_d128_all4_kernel<<<dim3(N_tok / 4, Hkv), 32>>>(dKd, dVd, don_c.k8, don_c.sc_k8, don_c.k4, don_c.sc_k4, don_c.nv, don_c.sc_nv, don_c.def, dPt, N_tok, Hkv);
    CHECK_CUDA(cudaDeviceSynchronize());

    LastKvScratchView ws{};
    ws.max_T = T; ws.dec_T_cap = 1; ws.splits_cap = 8;
    CHECK_CUDA(cudaMalloc(&ws.q_hi0,   T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.q_hi1,   T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.qn_u,    T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.qn_flat, T * Hq * 2 * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.out_own, T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.out_h0,  T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.out_h1,  T * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.part_own, ws.splits_cap * ws.dec_T_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_h0,  ws.splits_cap * ws.dec_T_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_h1,  ws.splits_cap * ws.dec_T_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_lse, ws.splits_cap * ws.dec_T_cap * Hq * 4));

    LastKvAdapterDesc ad{};
    ad.cross_head = true; ad.has_dyn = true; ad.dyn_rank = R; ad.rope_dim = 0; ad.nope_dim = D;
    ad.mk_rope_a = nullptr; ad.mk_rope_b = nullptr; ad.mk_nope = dMkn; ad.mv = dMv;
    ad.dynq_w1 = dDq1; ad.dynq_w3 = dDq3; ad.dynq_w2 = dDq2;
    ad.dyno_w1 = dDo1; ad.dyno_wq = dDoq; ad.dyno_w2 = dDo2;

    LastKvZoneConfig zone{};
    zone.chunk_size = 16; zone.sink_tokens = 8; zone.prev_chunk_mode = 1;
    zone.donor_after_consumer = true; zone.own_cap_pages = 1;

    // CPU reference for Muse <128, 0> xhdual + DynQ/DynO at t=0 (pos=60)
    std::vector<float> ref_y(Hq * D, 0.0f);
    for (int hq = 0; hq < Hq; ++hq) {
        const int o_kv = hq / G;
        const float* qr = hQ_f.data() + hq * D;
        float ss_qn = 0.0f;
        for (int i = 0; i < D; ++i) ss_qn += qr[i] * qr[i];
        const float inv_qn = 1.0f / std::sqrt(ss_qn / D + 1e-6f);
        std::vector<float> qnu(D);
        for (int i = 0; i < D; ++i) qnu[i] = bf16_round(qr[i] * inv_qn);
        std::vector<float> qnf(2 * D, 0.0f);
        for (int k = 0; k < D; ++k)
            for (int c = 0; c < 2 * D; ++c)
                qnf[c] += qr[k] * mkn_f[(o_kv * D + k) * (2 * D) + c];
        std::vector<float> act(R, 0.0f);
        for (int ri = 0; ri < R; ++ri) {
            float h1 = 0.0f, h3 = 0.0f;
            for (int k = 0; k < D; ++k) {
                h1 += qnu[k] * dq1_f[(hq * D + k) * R + ri];
                h3 += qnu[k] * dq3_f[(hq * D + k) * R + ri];
            }
            act[ri] = silu_cpu(h1) * h3;
        }
        float ss_f = 0.0f; for (float v : qnf) ss_f += v * v;
        const float qn_rms = std::sqrt(ss_f / (2 * D) + 1e-6f);
        std::vector<float> qh0(D), qh1(D);
        for (int c = 0; c < 2 * D; ++c) {
            float dq = 0.0f;
            for (int ri = 0; ri < R; ++ri) dq += act[ri] * dq2_f[(hq * R + ri) * (2 * D) + c];
            const float val = bf16_round(qnf[c] + std::tanh(std::max(-20.0f, std::min(20.0f, dq))) * qn_rms);
            if (c < D) qh0[c] = val; else qh1[c - D] = val;
        }
        const int q_pos = hPos[0], own_cut = std::max(q_pos - zone.chunk_size + 1, 0);
        std::vector<float> sc(q_pos + 1);
        std::vector<bool> cur_f(q_pos + 1);
        float mx = -1e30f;
        for (int p = 0; p <= q_pos; ++p) {
            bool cur = (p >= own_cut) || (p >= q_pos) || (p < zone.sink_tokens);
            cur_f[p] = cur;
            float s = 0.0f;
            if (cur) { for (int d = 0; d < D; ++d) s += qr[d] * hKo_f[(p * Hkv + o_kv) * D + d]; }
            else { for (int d = 0; d < D; ++d) s += qh0[d] * hKd_f[(p * Hkv + 0) * D + d] + qh1[d] * hKd_f[(p * Hkv + 1) * D + d]; }
            sc[p] = s * qk_scale;
            mx = std::max(mx, sc[p]);
        }
        float z = 0.0f;
        for (float& v : sc) { v = std::exp(v - mx); z += v; }
        std::vector<float> o_own(D, 0.0f), oh(2 * D, 0.0f);
        for (int p = 0; p <= q_pos; ++p) {
            float pr = sc[p] / z;
            if (cur_f[p]) { for (int d = 0; d < D; ++d) o_own[d] += pr * hVo_f[(p * Hkv + o_kv) * D + d]; }
            else { for (int d = 0; d < D; ++d) { oh[d] += pr * hVd_f[(p * Hkv + 0) * D + d]; oh[D + d] += pr * hVd_f[(p * Hkv + 1) * D + d]; } }
        }
        for (float& v : o_own) v = bf16_round(v);
        for (float& v : oh) v = bf16_round(v);
        std::vector<float> olin(D, 0.0f);
        for (int k = 0; k < 2 * D; ++k) for (int d = 0; d < D; ++d) olin[d] += oh[k] * mv_f[(o_kv * 2 * D + k) * D + d];
        float ss_oh = 0.0f, ss_ol = 0.0f;
        for (float v : oh) ss_oh += v * v;
        for (float v : olin) ss_ol += v * v;
        const float inv_oh = 1.0f / std::sqrt(ss_oh / (2 * D) + 1e-6f);
        const float ol_rms = std::sqrt(ss_ol / D + 1e-6f);
        std::vector<float> gact(R, 0.0f);
        for (int ri = 0; ri < R; ++ri) {
            float g1 = 0.0f, gq = 0.0f;
            for (int k = 0; k < 2 * D; ++k) g1 += (oh[k] * inv_oh) * do1_f[(hq * 2 * D + k) * R + ri];
            for (int k = 0; k < D; ++k) gq += qnu[k] * doq_f[(hq * D + k) * R + ri];
            gact[ri] = silu_cpu(g1) * gq;
        }
        for (int d = 0; d < D; ++d) {
            float dv = 0.0f;
            for (int ri = 0; ri < R; ++ri) dv += gact[ri] * do2_f[(hq * R + ri) * D + d];
            float comb = o_own[d] + olin[d] + std::tanh(std::max(-20.0f, std::min(20.0f, dv))) * ol_rms;
            ref_y[hq * D + d] = comb * sigmoid_cpu(hG_f[hq * D + d]);
        }
    }

    const LastKvStorageKind fmts[5] = {LastKvStorageKind::BF16, LastKvStorageKind::K8V8, LastKvStorageKind::K4V4, LastKvStorageKind::NVFP4, LastKvStorageKind::DEFECT};
    const char* names[5] = {"BF16", "K8V8", "K4V4", "NVFP4", "DEFECT"};
    const float min_cos[5] = {0.9998f, 0.9985f, 0.970f, 0.980f, 0.85f};
    for (int fi = 0; fi < 5; ++fi) {
        launch_fleet_lastkv_consumer_attention(
            dQ, own_c.view(fmts[fi], dPt), don_c.view(fmts[fi], dPt), ad, zone, ws,
            dPos, nullptr, 0, dG, Hq * D, dY, 1, Hq, Hkv, D, /*rope_rot=*/0, false, qk_scale);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hY_b(Hq * D);
        CHECK_CUDA(cudaMemcpy(hY_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
        std::vector<float> hY(Hq * D);
        for (size_t i = 0; i < hY.size(); ++i) hY[i] = __bfloat162float(hY_b[i]);
        const float cs = cosine_sim(ref_y, hY);
        std::printf("  [G2b] Muse <128,0> GLOBAL_NOPE xhdual+Dyn %6s: cos=%.6f\n", names[fi], cs);
        CHECK_TRUE(cs >= min_cos[fi], "Muse <128,0> xhdual+Dyn parity failed");
    }

    // WHT-64 epilogue parity on Muse <128, 0>
    launch_fleet_lastkv_consumer_attention(
        dQ, own_c.view(LastKvStorageKind::BF16, dPt), don_c.view(LastKvStorageKind::BF16, dPt), ad, zone, ws,
        dPos, nullptr, 0, dG, Hq * D, dY, 1, Hq, Hkv, D, /*rope_rot=*/0, true, qk_scale);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__half> hYh(Hq * D);
    CHECK_CUDA(cudaMemcpy(hYh.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
    std::vector<float> ref_rot = ref_y, got_rot(Hq * D);
    for (int b = 0; b < (Hq * D) / 64; ++b) wht64_cpu_block(ref_rot.data() + b * 64);
    for (size_t i = 0; i < got_rot.size(); ++i) got_rot[i] = __half2float(hYh[i]);
    CHECK_TRUE(cosine_sim(ref_rot, got_rot) > 0.9998f, "Muse <128,0> WHT-64 epilogue parity failed");

    // CUDA Graph capture at pos=0 -> replay at pos=60 on Muse <128, 0>
    cudaStream_t gst; CHECK_CUDA(cudaStreamCreate(&gst));
    int32_t* dPg; CHECK_CUDA(cudaMalloc(&dPg, 4));
    int32_t p0 = 0, p60 = 60;
    CHECK_CUDA(cudaMemcpy(dPg, &p0, 4, cudaMemcpyHostToDevice));
    cudaGraph_t gr; cudaGraphExec_t ex;
    CHECK_CUDA(cudaStreamBeginCapture(gst, cudaStreamCaptureModeGlobal));
    launch_fleet_lastkv_consumer_attention(
        dQ, own_c.view(LastKvStorageKind::BF16, dPt), don_c.view(LastKvStorageKind::BF16, dPt), ad, zone, ws,
        dPg, nullptr, 0, dG, Hq * D, dY, 1, Hq, Hkv, D, /*rope_rot=*/0, false, qk_scale, gst);
    CHECK_CUDA(cudaStreamEndCapture(gst, &gr));
    CHECK_CUDA(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    CHECK_CUDA(cudaMemcpyAsync(dPg, &p60, 4, cudaMemcpyHostToDevice, gst));
    CHECK_CUDA(cudaGraphLaunch(ex, gst));
    CHECK_CUDA(cudaStreamSynchronize(gst));
    std::vector<__nv_bfloat16> hYg_b(Hq * D);
    CHECK_CUDA(cudaMemcpy(hYg_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
    std::vector<float> hYg(Hq * D);
    for (size_t i = 0; i < hYg.size(); ++i) hYg[i] = __bfloat162float(hYg_b[i]);
    CHECK_TRUE(cosine_sim(ref_y, hYg) > 0.9998f, "Muse <128,0> CUDA Graph replay failed");
    std::printf("[PASS] Test G2: Muse <128,0> GLOBAL_NOPE (xhdual+DynQ/O, all 5 KV formats, WHT-64, CUDA Graph) OK\n");

    cudaGraphExecDestroy(ex); cudaGraphDestroy(gr); cudaStreamDestroy(gst); cudaFree(dPg);
    own_c.free_all(); don_c.free_all();
    cudaFree(dQ); cudaFree(dG); cudaFree(dKo); cudaFree(dVo); cudaFree(dKd); cudaFree(dVd);
    cudaFree(dMkn); cudaFree(dMv); cudaFree(dDq1); cudaFree(dDq3); cudaFree(dDq2);
    cudaFree(dDo1); cudaFree(dDoq); cudaFree(dDo2); cudaFree(dY); cudaFree(dPt); cudaFree(dPos);
    cudaFree(ws.q_hi0); cudaFree(ws.q_hi1); cudaFree(ws.qn_u); cudaFree(ws.qn_flat);
    cudaFree(ws.out_own); cudaFree(ws.out_h0); cudaFree(ws.out_h1);
    cudaFree(ws.part_own); cudaFree(ws.part_h0); cudaFree(ws.part_h1); cudaFree(ws.part_lse);
}

// ============================================================================
// GPU Test G3: Mistral 5 Nano <256, 0> via REAL `nemochonk::nope_mqa_kv_scatter*`
//              Per-Token Split MQA Layouts (all 5 formats + sliding_1c + sparse DSA + CUDA Graph)
//              + Flash-Next <256, 64> (Hq=24, Hkv=2)
// ============================================================================
void test_gpu_nano_256_0_and_flash_next_256_64() {
    using namespace optc::q4_lastkv;
    constexpr int D = 256, Hq = 16;
    const int N_tok = 64;

    std::mt19937 rng(2026000);
    std::normal_distribution<float> nd(0.0f, 0.25f), wnd(0.0f, 0.08f);
    auto mk_bf16 = [&](size_t n, std::normal_distribution<float>& dist, std::vector<float>& f_out) {
        f_out.resize(n);
        std::vector<__nv_bfloat16> b(n);
        for (size_t i = 0; i < n; ++i) { b[i] = __float2bfloat16(dist(rng)); f_out[i] = __bfloat162float(b[i]); }
        return b;
    };

    // 1) Nano Q-only ungated norm with ROPE_ROT=0 (compile-time NoPE!)
    {
        std::vector<float> hQ_f, hGam(D);
        auto hQ = mk_bf16(Hq * D, nd, hQ_f);
        for (int i = 0; i < D; ++i) hGam[i] = 0.7f + 0.5f * (static_cast<float>(i) / D);
        __nv_bfloat16 *dQi, *dQo;
        float* dGam;
        int32_t* dP;
        int32_t p = 123456;
        CHECK_CUDA(cudaMalloc(&dQi, hQ.size() * 2)); CHECK_CUDA(cudaMemcpy(dQi, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dQo, hQ.size() * 2));
        CHECK_CUDA(cudaMalloc(&dGam, D * 4)); CHECK_CUDA(cudaMemcpy(dGam, hGam.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dP, 4)); CHECK_CUDA(cudaMemcpy(dP, &p, 4, cudaMemcpyHostToDevice));
        launch_fleet_lastkv_q_only_norm_rope(dQi, dQo, dGam, dP, 1, Hq, D, 0, Hq * D, 10000.0f, 1e-5f);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> gb(Hq * D);
        CHECK_CUDA(cudaMemcpy(gb.data(), dQo, gb.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> got(gb.size()), ref(gb.size());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(gb[i]);
        for (int h = 0; h < Hq; ++h) {
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += static_cast<double>(hQ_f[h * D + d]) * hQ_f[h * D + d];
            double inv = 1.0 / std::sqrt(ss / D + 1e-5);
            for (int d = 0; d < D; ++d) ref[h * D + d] = static_cast<float>(hQ_f[h * D + d] * inv * hGam[d]);
        }
        CHECK_TRUE(cosine_sim(ref, got) > 0.99995f, "Nano <256,0> Q-only NoPE RMSNorm parity failed");
        cudaFree(dQi); cudaFree(dQo); cudaFree(dGam); cudaFree(dP);
    }

    // 2) Nano <256, 0> Per-Token Split MQA (REAL `nemochonk::nope_mqa_kv_scatter*`!)
    //    Testing ALL 5 Nano formats (FP16, K8V8, unrotated K4V4, 144B NVFP4, 64B DEFECT Mode 0)
    //    + sliding_1c (own + donor) + 1-token sparse DSA `sparse_tok_ids` + CUDA Graph!
    std::vector<float> hQ_f, hKo_f, hVo_f, hKd_f, hVd_f, hMk_f, hMv_f;
    auto hQ  = mk_bf16(Hq * D, nd, hQ_f);
    auto hKo = mk_bf16(N_tok * D, nd, hKo_f);
    auto hVo = mk_bf16(N_tok * D, nd, hVo_f);
    auto hKd = mk_bf16(N_tok * D, nd, hKd_f);
    auto hVd = mk_bf16(N_tok * D, nd, hVd_f);
    auto hMk = mk_bf16(D * D, wnd, hMk_f);
    auto hMv = mk_bf16(D * D, wnd, hMv_f);

    __nv_bfloat16 *dQ, *dKo, *dVo, *dKd, *dVd, *dMk, *dMv, *dY;
    int32_t *dPt, *dPos, *dAllPos;
    CHECK_CUDA(cudaMalloc(&dQ, hQ.size() * 2));   CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dKo, hKo.size() * 2)); CHECK_CUDA(cudaMemcpy(dKo, hKo.data(), hKo.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dVo, hVo.size() * 2)); CHECK_CUDA(cudaMemcpy(dVo, hVo.data(), hVo.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dKd, hKd.size() * 2)); CHECK_CUDA(cudaMemcpy(dKd, hKd.data(), hKd.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dVd, hVd.size() * 2)); CHECK_CUDA(cudaMemcpy(dVd, hVd.data(), hVd.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dMk, hMk.size() * 2)); CHECK_CUDA(cudaMemcpy(dMk, hMk.data(), hMk.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dMv, hMv.size() * 2)); CHECK_CUDA(cudaMemcpy(dMv, hMv.data(), hMv.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dY, Hq * D * 2));
    int32_t pt0 = 0, pos60 = 60;
    std::vector<int32_t> hAllPos(N_tok);
    for (int i = 0; i < N_tok; ++i) hAllPos[i] = i;
    CHECK_CUDA(cudaMalloc(&dPt, 4)); CHECK_CUDA(cudaMemcpy(dPt, &pt0, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dPos, 4)); CHECK_CUDA(cudaMemcpy(dPos, &pos60, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dAllPos, N_tok * 4)); CHECK_CUDA(cudaMemcpy(dAllPos, hAllPos.data(), N_tok * 4, cudaMemcpyHostToDevice));

    struct NanoFiveSplit {
        __half *kf16, *vf16;
        int8_t *ki8, *vi8;
        float *ksc8, *vsc8;
        uint8_t *ku4, *vu4;
        float *ksc4, *vsc4;
        uint8_t *knv, *vnv;
        float *kscnv, *vscnv;
        uint8_t *kdef, *vdef;
        float *kscdef, *vscdef;
        void alloc_and_scatter(const __nv_bfloat16* dKin, const __nv_bfloat16* dVin,
                               const int32_t* dPt, const int32_t* dAllPos, int N_tok) {
            CHECK_CUDA(cudaMalloc(&kf16, 512ULL * 256 * 2));   CHECK_CUDA(cudaMalloc(&vf16, 512ULL * 256 * 2));
            CHECK_CUDA(cudaMalloc(&ki8,  512ULL * 256));       CHECK_CUDA(cudaMalloc(&vi8,  512ULL * 256));
            CHECK_CUDA(cudaMalloc(&ksc8, 512ULL * 4));         CHECK_CUDA(cudaMalloc(&vsc8, 512ULL * 4));
            CHECK_CUDA(cudaMalloc(&ku4,  512ULL * 128));       CHECK_CUDA(cudaMalloc(&vu4,  512ULL * 128));
            CHECK_CUDA(cudaMalloc(&ksc4, 512ULL * 4));         CHECK_CUDA(cudaMalloc(&vsc4, 512ULL * 4));
            CHECK_CUDA(cudaMalloc(&knv,  512ULL * 144));       CHECK_CUDA(cudaMalloc(&vnv,  512ULL * 144));
            CHECK_CUDA(cudaMalloc(&kscnv, 512ULL * 4));        CHECK_CUDA(cudaMalloc(&vscnv, 512ULL * 4));
            CHECK_CUDA(cudaMalloc(&kdef, 512ULL * 64));        CHECK_CUDA(cudaMalloc(&vdef, 512ULL * 64));
            CHECK_CUDA(cudaMalloc(&kscdef, 512ULL * 4));       CHECK_CUDA(cudaMalloc(&vscdef, 512ULL * 4));
            // Populate using the ACTUAL production `nemochonk::nope_mqa_kv_scatter*` kernels!
            optc::kernels::nemochonk::nope_mqa_kv_scatter<__nv_bfloat16>(
                dKin, dVin, kf16, vf16, ki8, vi8, ksc8, vsc8, dPt, dAllPos, N_tok);
            optc::kernels::nemochonk::nope_mqa_kv_scatter_k4v4<__nv_bfloat16>(
                dKin, dVin, ku4, vu4, ksc4, vsc4, dPt, dAllPos, N_tok);
            optc::kernels::nemochonk::nope_mqa_kv_scatter_nvfp4<__nv_bfloat16>(
                dKin, dVin, knv, vnv, kscnv, vscnv, dPt, dAllPos, N_tok);
            optc::kernels::nemochonk::nope_mqa_kv_scatter_defect<__nv_bfloat16>(
                dKin, dVin, kdef, vdef, kscdef, vscdef, dPt, dAllPos, N_tok);
        }
        LastKvNanoCacheView view(LastKvStorageKind kind, const int32_t* pt) const {
            LastKvNanoCacheView v{}; v.kind = kind; v.page_tbl = pt;
            if (kind == LastKvStorageKind::BF16)       { v.k_pages = kf16; v.v_pages = vf16; }
            else if (kind == LastKvStorageKind::K8V8)  { v.k_pages = ki8;  v.v_pages = vi8;  v.k_scales = ksc8;   v.v_scales = vsc8; }
            else if (kind == LastKvStorageKind::K4V4)  { v.k_pages = ku4;  v.v_pages = vu4;  v.k_scales = ksc4;   v.v_scales = vsc4; }
            else if (kind == LastKvStorageKind::NVFP4) { v.k_pages = knv;  v.v_pages = vnv;  v.k_scales = kscnv;  v.v_scales = vscnv; }
            else                                       { v.k_pages = kdef; v.v_pages = vdef; v.k_scales = kscdef; v.v_scales = vscdef; }
            return v;
        }
        void free_all() {
            cudaFree(kf16); cudaFree(vf16); cudaFree(ki8); cudaFree(vi8); cudaFree(ksc8); cudaFree(vsc8);
            cudaFree(ku4); cudaFree(vu4); cudaFree(ksc4); cudaFree(vsc4);
            cudaFree(knv); cudaFree(vnv); cudaFree(kscnv); cudaFree(vscnv);
            cudaFree(kdef); cudaFree(vdef); cudaFree(kscdef); cudaFree(vscdef);
        }
    } nano_own, nano_don;
    nano_own.alloc_and_scatter(dKo, dVo, dPt, dAllPos, N_tok);
    nano_don.alloc_and_scatter(dKd, dVd, dPt, dAllPos, N_tok);
    CHECK_CUDA(cudaDeviceSynchronize());

    LastKvScratchView ws{};
    ws.max_T = 1; ws.dec_T_cap = 1; ws.splits_cap = 8;
    CHECK_CUDA(cudaMalloc(&ws.q_hi0, Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.out_own, Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.out_h0,  Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.part_own, ws.splits_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_h0,  ws.splits_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_lse, ws.splits_cap * Hq * 4));

    LastKvAdapterDesc ad{};
    ad.cross_head = false; ad.mk_nope = dMk; ad.mv = dMv; ad.rope_dim = 0; ad.nope_dim = 256;
    LastKvZoneConfig zone{};
    zone.chunk_size = 16; zone.sink_tokens = 8; zone.prev_chunk_mode = 1;
    zone.donor_after_consumer = true; zone.own_cap_pages = 1;

    // CPU reference (Nano MQA Hkv=1, sliding_1c own+donor, optional 1-token sparse DSA subset!)
    auto nano_cpu_ref = [&](const std::vector<int32_t>* sparse_ids) {
        std::vector<float> out(Hq * D, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int own_cut = std::max(pos60 - zone.chunk_size + 1, 0);
        std::vector<int> toks;
        if (sparse_ids) {
            for (int32_t p : *sparse_ids) if (p >= 0 && p <= pos60) toks.push_back(p);
        } else {
            for (int p = 0; p <= pos60; ++p) toks.push_back(p);
        }
        for (int hq = 0; hq < Hq; ++hq) {
            std::vector<float> qp(D, 0.0f);
            for (int r = 0; r < D; ++r) {
                float s = 0.0f;
                for (int c = 0; c < D; ++c) s += hQ_f[hq * D + c] * hMk_f[r * D + c];
                qp[r] = bf16_round(s);
            }
            std::vector<float> sc(toks.size());
            std::vector<bool> cur_f(toks.size());
            float mx = -1e30f;
            for (size_t i = 0; i < toks.size(); ++i) {
                const int p = toks[i];
                const bool cur = (p >= own_cut) || (p >= pos60) || (p < zone.sink_tokens);
                cur_f[i] = cur;
                float dot = 0.0f;
                if (cur) { for (int d = 0; d < D; ++d) dot += hQ_f[hq * D + d] * hKo_f[p * D + d]; }
                else     { for (int d = 0; d < D; ++d) dot += qp[d] * hKd_f[p * D + d]; }
                sc[i] = dot * scale;
                mx = std::max(mx, sc[i]);
            }
            float z = 0.0f;
            for (float& v : sc) { v = std::exp(v - mx); z += v; }
            std::vector<float> o_own(D, 0.0f), o_don(D, 0.0f);
            for (size_t i = 0; i < toks.size(); ++i) {
                const int p = toks[i];
                const float pr = sc[i] / z;
                if (cur_f[i]) { for (int d = 0; d < D; ++d) o_own[d] += pr * hVo_f[p * D + d]; }
                else          { for (int d = 0; d < D; ++d) o_don[d] += pr * hVd_f[p * D + d]; }
            }
            for (float& v : o_own) v = bf16_round(v);
            for (float& v : o_don) v = bf16_round(v);
            for (int d = 0; d < D; ++d) {
                float s = 0.0f;
                for (int k = 0; k < D; ++k) s += o_don[k] * hMv_f[k * D + d];
                out[hq * D + d] = o_own[d] + s;
            }
        }
        return out;
    };

    const auto ref_dense = nano_cpu_ref(nullptr);
    const LastKvStorageKind fmts[5] = {LastKvStorageKind::BF16, LastKvStorageKind::K8V8, LastKvStorageKind::K4V4, LastKvStorageKind::NVFP4, LastKvStorageKind::DEFECT};
    const char* names[5] = {"FP16", "K8V8", "K4V4", "NVFP4", "DEFECT"};
    const float min_cos[5] = {0.9998f, 0.9990f, 0.975f, 0.985f, 0.85f};
    for (int fi = 0; fi < 5; ++fi) {
        launch_nano_lastkv_consumer_attention(
            dQ, nano_own.view(fmts[fi], dPt), nano_don.view(fmts[fi], dPt),
            ad, zone, ws, dPos, nullptr, 0, dY, 1, Hq);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hY_b(Hq * D);
        CHECK_CUDA(cudaMemcpy(hY_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
        std::vector<float> hY(Hq * D);
        for (size_t i = 0; i < hY.size(); ++i) hY[i] = __bfloat162float(hY_b[i]);
        const float cs = cosine_sim(ref_dense, hY);
        std::printf("  [G3a] Nano <256,0> REAL split MQA %6s: cos=%.6f\n", names[fi], cs);
        CHECK_TRUE(cs >= min_cos[fi], "Nano <256,0> REAL split MQA parity failed");
    }

    // 1-token sparse DSA `sparse_tok_ids` parity (selecting 20 arbitrary tokens spanning sink, donor, and own!)
    {
        std::vector<int32_t> hSp = {0, 3, 7, 10, 14, 19, 22, 27, 31, 35, 39, 43, 45, 48, 50, 53, 55, 57, 59, 60};
        int32_t* dSp = nullptr;
        CHECK_CUDA(cudaMalloc(&dSp, hSp.size() * 4));
        CHECK_CUDA(cudaMemcpy(dSp, hSp.data(), hSp.size() * 4, cudaMemcpyHostToDevice));
        const auto ref_sp = nano_cpu_ref(&hSp);
        launch_nano_lastkv_consumer_attention(
            dQ, nano_own.view(LastKvStorageKind::K4V4, dPt), nano_don.view(LastKvStorageKind::K4V4, dPt),
            ad, zone, ws, dPos, dSp, static_cast<int>(hSp.size()), dY, 1, Hq);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hY_b(Hq * D);
        CHECK_CUDA(cudaMemcpy(hY_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
        std::vector<float> hY(Hq * D);
        for (size_t i = 0; i < hY.size(); ++i) hY[i] = __bfloat162float(hY_b[i]);
        const float cs_sp = cosine_sim(ref_sp, hY);
        std::printf("  [G3b] Nano <256,0> 1-tok sparse DSA (K4V4 unrotated): cos=%.6f\n", cs_sp);
        CHECK_TRUE(cs_sp >= 0.975f, "Nano <256,0> 1-token sparse DSA parity failed");
        cudaFree(dSp);
    }

    // CUDA Graph capture/replay on Nano <256, 0> REAL split MQA
    cudaStream_t gst; CHECK_CUDA(cudaStreamCreate(&gst));
    int32_t* dPg; CHECK_CUDA(cudaMalloc(&dPg, 4));
    int32_t p0 = 0;
    CHECK_CUDA(cudaMemcpy(dPg, &p0, 4, cudaMemcpyHostToDevice));
    cudaGraph_t gr; cudaGraphExec_t ex;
    CHECK_CUDA(cudaStreamBeginCapture(gst, cudaStreamCaptureModeGlobal));
    launch_nano_lastkv_consumer_attention(
        dQ, nano_own.view(LastKvStorageKind::BF16, dPt), nano_don.view(LastKvStorageKind::BF16, dPt),
        ad, zone, ws, dPg, nullptr, 0, dY, 1, Hq, gst);
    CHECK_CUDA(cudaStreamEndCapture(gst, &gr));
    CHECK_CUDA(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    CHECK_CUDA(cudaMemcpyAsync(dPg, &pos60, 4, cudaMemcpyHostToDevice, gst));
    CHECK_CUDA(cudaGraphLaunch(ex, gst));
    CHECK_CUDA(cudaStreamSynchronize(gst));
    std::vector<__nv_bfloat16> hYg_b(Hq * D);
    CHECK_CUDA(cudaMemcpy(hYg_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
    std::vector<float> hYg(Hq * D);
    for (size_t i = 0; i < hYg.size(); ++i) hYg[i] = __bfloat162float(hYg_b[i]);
    CHECK_TRUE(cosine_sim(ref_dense, hYg) > 0.9998f, "Nano <256,0> CUDA Graph replay failed");
    std::printf("[PASS] Test G3: Mistral 5 Nano <256,0> REAL split MQA (all 5 formats + sparse DSA + CUDA Graph) OK\n");

    // 3) Flash-Next <256, 64> (Hq=24, Hkv=2 -> G=12 non-pow2 GQA!) xhdual across BF16 + K4V4 + DEFECT
    {
        constexpr int fnHq = 24, fnHkv = 2, fnG = 12, fnR = 64, fnHalfR = 32, fnNope = 192;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> fQ_f, fG_f, fKd_f, fVd_f, fMkn_f, fMv_f;
        auto fQ   = mk_bf16(fnHq * D, nd, fQ_f);
        auto fG   = mk_bf16(fnHq * D, nd, fG_f);
        auto fKd  = mk_bf16(N_tok * fnHkv * D, nd, fKd_f);
        auto fVd  = mk_bf16(N_tok * fnHkv * D, nd, fVd_f);
        auto fMkn = mk_bf16(2 * fnNope * (2 * fnNope), wnd, fMkn_f);
        auto fMv  = mk_bf16(2 * (2 * D) * D, wnd, fMv_f);
        std::vector<float> fra(2 * 2 * fnHalfR), frb(2 * 2 * fnHalfR);
        for (size_t i = 0; i < fra.size(); ++i) { fra[i] = nd(rng); frb[i] = nd(rng); }

        __nv_bfloat16 *dfQ, *dfG, *dfKd, *dfVd, *dfMkn, *dfMv, *dfY, *dfKbf, *dfVbf;
        uint32_t *dfK8, *dfK4, *dfNv, *dfDef;
        float *dfRa, *dfRb, *dfSc8, *dfSc4, *dfScNv;
        CHECK_CUDA(cudaMalloc(&dfQ, fQ.size() * 2));     CHECK_CUDA(cudaMemcpy(dfQ, fQ.data(), fQ.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dfG, fG.size() * 2));     CHECK_CUDA(cudaMemcpy(dfG, fG.data(), fG.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dfKd, fKd.size() * 2));   CHECK_CUDA(cudaMemcpy(dfKd, fKd.data(), fKd.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dfVd, fVd.size() * 2));   CHECK_CUDA(cudaMemcpy(dfVd, fVd.data(), fVd.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dfMkn, fMkn.size() * 2)); CHECK_CUDA(cudaMemcpy(dfMkn, fMkn.data(), fMkn.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dfMv, fMv.size() * 2));   CHECK_CUDA(cudaMemcpy(dfMv, fMv.data(), fMv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dfRa, fra.size() * 4));   CHECK_CUDA(cudaMemcpy(dfRa, fra.data(), fra.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dfRb, frb.size() * 4));   CHECK_CUDA(cudaMemcpy(dfRb, frb.data(), frb.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dfY, fnHq * D * 2));
        CHECK_CUDA(cudaMalloc(&dfKbf, fnHkv * 512ULL * D * 2)); CHECK_CUDA(cudaMalloc(&dfVbf, fnHkv * 512ULL * D * 2));
        CHECK_CUDA(cudaMalloc(&dfK8,  fnHkv * 128ULL * 512 * 4)); CHECK_CUDA(cudaMalloc(&dfSc8, fnHkv * 128ULL * 8 * 4));
        CHECK_CUDA(cudaMalloc(&dfK4,  fnHkv * 128ULL * 256 * 4)); CHECK_CUDA(cudaMalloc(&dfSc4, fnHkv * 128ULL * 8 * 4));
        CHECK_CUDA(cudaMalloc(&dfNv,  fnHkv * 128ULL * 288 * 4)); CHECK_CUDA(cudaMalloc(&dfScNv, fnHkv * 128ULL * 8 * 4));
        CHECK_CUDA(cudaMalloc(&dfDef, fnHkv * 128ULL * 136 * 4));
        scatter_bf16_page_kernel<D><<<dim3(N_tok, fnHkv), D>>>(dfKd, dfVd, dfKbf, dfVbf, dPt, N_tok, fnHkv);
        quantize_kv_d256_all4_kernel<<<dim3(N_tok / 4, fnHkv), 32>>>(dfKd, dfVd, dfK8, dfSc8, dfK4, dfSc4, dfNv, dfScNv, dfDef, dPt, N_tok, fnHkv);
        CHECK_CUDA(cudaDeviceSynchronize());

        LastKvScratchView fws{};
        fws.max_T = 1; fws.dec_T_cap = 1; fws.splits_cap = 8;
        CHECK_CUDA(cudaMalloc(&fws.q_hi0,   fnHq * D * 2));
        CHECK_CUDA(cudaMalloc(&fws.q_hi1,   fnHq * D * 2));
        CHECK_CUDA(cudaMalloc(&fws.qn_u,    fnHq * fnNope * 2));
        CHECK_CUDA(cudaMalloc(&fws.qn_flat, fnHq * 2 * fnNope * 4));
        CHECK_CUDA(cudaMalloc(&fws.out_own, fnHq * D * 2));
        CHECK_CUDA(cudaMalloc(&fws.out_h0,  fnHq * D * 2));
        CHECK_CUDA(cudaMalloc(&fws.out_h1,  fnHq * D * 2));
        CHECK_CUDA(cudaMalloc(&fws.part_own, fws.splits_cap * fnHq * D * 4));
        CHECK_CUDA(cudaMalloc(&fws.part_h0,  fws.splits_cap * fnHq * D * 4));
        CHECK_CUDA(cudaMalloc(&fws.part_h1,  fws.splits_cap * fnHq * D * 4));
        CHECK_CUDA(cudaMalloc(&fws.part_lse, fws.splits_cap * fnHq * 4));

        std::vector<float> ref_fn(fnHq * D, 0.0f);
        for (int hq = 0; hq < fnHq; ++hq) {
            const int o_kv = hq / fnG;
            const float* qr = fQ_f.data() + hq * D;
            std::vector<float> qh0(D), qh1(D);
            for (int f = 0; f < fnHalfR; ++f) {
                float q0 = qr[f], q1 = qr[fnHalfR + f];
                float a0 = fra[(0 * 2 + o_kv) * fnHalfR + f], b0 = frb[(0 * 2 + o_kv) * fnHalfR + f];
                float a1 = fra[(1 * 2 + o_kv) * fnHalfR + f], b1 = frb[(1 * 2 + o_kv) * fnHalfR + f];
                qh0[f] = bf16_round(a0 * q0 + b0 * q1); qh0[fnHalfR + f] = bf16_round(-b0 * q0 + a0 * q1);
                qh1[f] = bf16_round(a1 * q0 + b1 * q1); qh1[fnHalfR + f] = bf16_round(-b1 * q0 + a1 * q1);
            }
            for (int c = 0; c < 2 * fnNope; ++c) {
                float s = 0.0f;
                for (int k = 0; k < fnNope; ++k) s += qr[fnR + k] * fMkn_f[(o_kv * fnNope + k) * (2 * fnNope) + c];
                if (c < fnNope) qh0[fnR + c] = bf16_round(s);
                else            qh1[fnR + (c - fnNope)] = bf16_round(s);
            }
            std::vector<float> sc(pos60 + 1); float mx = -1e30f;
            for (int p = 0; p <= pos60; ++p) {
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += qh0[d] * fKd_f[(p * fnHkv + 0) * D + d] + qh1[d] * fKd_f[(p * fnHkv + 1) * D + d];
                sc[p] = s * scale; mx = std::max(mx, sc[p]);
            }
            float z = 0.0f; for (float& v : sc) { v = std::exp(v - mx); z += v; }
            std::vector<float> oh(2 * D, 0.0f);
            for (int p = 0; p <= pos60; ++p) {
                float pr = sc[p] / z;
                for (int d = 0; d < D; ++d) { oh[d] += pr * fVd_f[(p * fnHkv + 0) * D + d]; oh[D + d] += pr * fVd_f[(p * fnHkv + 1) * D + d]; }
            }
            for (float& v : oh) v = bf16_round(v);
            for (int d = 0; d < D; ++d) {
                float s = 0.0f;
                for (int k = 0; k < 2 * D; ++k) s += oh[k] * fMv_f[(o_kv * 2 * D + k) * D + d];
                ref_fn[hq * D + d] = s * sigmoid_cpu(fG_f[hq * D + d]);
            }
        }

        LastKvAdapterDesc fad{};
        fad.cross_head = true; fad.has_dyn = false; fad.rope_dim = 64; fad.nope_dim = 192;
        fad.mk_rope_a = dfRa; fad.mk_rope_b = dfRb; fad.mk_nope = dfMkn; fad.mv = dfMv;
        LastKvZoneConfig fzone{}; fzone.chunk_size = 0; fzone.sink_tokens = 0; fzone.own_cap_pages = 0;
        const char* fn_names[5] = {"BF16", "K8V8", "K4V4", "NVFP4", "DEFECT"};
        for (int fi : {0, 2, 4}) {
            LastKvCacheView fov{}, fdv{};
            fov.kind = fmts[fi]; fdv.kind = fmts[fi]; fdv.page_tbl = dPt;
            if (fi == 0)      { fdv.bf16_k = dfKbf; fdv.bf16_v = dfVbf; }
            else if (fi == 2) { fdv.quant_kv = dfK4; fdv.quant_sc = dfSc4; }
            else              { fdv.quant_kv = dfDef; }
            launch_fleet_lastkv_consumer_attention(dfQ, fov, fdv, fad, fzone, fws, dPos, nullptr, 0, dfG, fnHq * D, dfY, 1, fnHq, fnHkv, D, 64, false);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> yb(fnHq * D);
            CHECK_CUDA(cudaMemcpy(yb.data(), dfY, yb.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<float> yf(fnHq * D);
            for (size_t i = 0; i < yf.size(); ++i) yf[i] = __bfloat162float(yb[i]);
            const float cs = cosine_sim(ref_fn, yf);
            CHECK_TRUE(cs >= min_cos[fi], "Flash-Next <256,64> Hq=24 parity failed");
            std::printf("  [G1]  Flash-Next <256,64> Hq=24 %6s: cos=%.6f\n", fn_names[fi], cs);
        }
        std::printf("[PASS] Test G1: Flash-Next <256,64> (Hq=24, Hkv=2, GQA=12) OK\n");
        cudaFree(dfQ); cudaFree(dfG); cudaFree(dfKd); cudaFree(dfVd); cudaFree(dfMkn); cudaFree(dfMv);
        cudaFree(dfRa); cudaFree(dfRb); cudaFree(dfY); cudaFree(dfKbf); cudaFree(dfVbf);
        cudaFree(dfK8); cudaFree(dfSc8); cudaFree(dfK4); cudaFree(dfSc4); cudaFree(dfNv); cudaFree(dfScNv); cudaFree(dfDef);
        cudaFree(fws.q_hi0); cudaFree(fws.q_hi1); cudaFree(fws.qn_u); cudaFree(fws.qn_flat);
        cudaFree(fws.out_own); cudaFree(fws.out_h0); cudaFree(fws.out_h1);
        cudaFree(fws.part_own); cudaFree(fws.part_h0); cudaFree(fws.part_h1); cudaFree(fws.part_lse);
    }

    cudaGraphExecDestroy(ex); cudaGraphDestroy(gr); cudaStreamDestroy(gst); cudaFree(dPg);
    nano_own.free_all(); nano_don.free_all();
    cudaFree(dQ); cudaFree(dKo); cudaFree(dVo); cudaFree(dKd); cudaFree(dVd);
    cudaFree(dMk); cudaFree(dMv); cudaFree(dY); cudaFree(dPt); cudaFree(dPos); cudaFree(dAllPos);
    cudaFree(ws.q_hi0); cudaFree(ws.out_own); cudaFree(ws.out_h0);
    cudaFree(ws.part_own); cudaFree(ws.part_h0); cudaFree(ws.part_lse);
}

// ============================================================================
// GPU Test G4: Qwen4 Batched Paged-KV LastKV (`c=1, 8, 32` + `NaN`-poisoned dummy rows
//              + pure-donor `own_cap_pages=0` + multi-page ring wrap `pos=1560`
//              + quantized `own_ring_scatter` across ALL 5 KV formats + CUDA Graph Replay!)
// ============================================================================
void test_gpu_qwen4_batched_paged_lastkv() {
    using namespace optc::q4_lastkv;
    constexpr int D = 256, ROPE_D = 64, HALF_R = 32, NOPE_D = 192, Hq = 16, Hkv = 2, G = 8, R = 64;
    constexpr int kMaxSlots = 32;

    // 1) Prove 10x smaller VmmPagedBlockPool with donor-only num_layers=1 vs unshared num_layers=10!
    auto q4_std = optc::ModelShape::qwen4_35b_a3b(true);
    auto q4_lkv = q4_std;
    q4_lkv.lastkv.enabled = true;
    q4_lkv.lastkv.chunk_size = 16;
    q4_lkv.lastkv.sink_tokens = 8;
    q4_lkv.lastkv.donor_layers = {27};
    q4_lkv.lastkv.consumer_layers = {3, 7, 11, 15, 19, 23, 31, 35, 39};
    for (int c : q4_lkv.lastkv.consumer_layers) q4_lkv.lastkv.consumer_to_donor[static_cast<size_t>(c)] = 27;

    {
        optc::VmmPagedBlockPool pool_std, pool_lkv;
        auto cfg_std = optc::build_lastkv_donor_paged_pool_config(q4_std, LastKvStorageKind::K4V4, 32, 4, 32, 0, false, true);
        auto cfg_lkv = optc::build_lastkv_donor_paged_pool_config(q4_lkv, LastKvStorageKind::K4V4, 32, 4, 32, 0, false, true);
        CHECK_TRUE(pool_std.init(cfg_std) && pool_lkv.init(cfg_lkv), "VmmPagedBlockPool init failed");
        const auto st_std = pool_std.stats();
        const auto st_lkv = pool_lkv.stats();
        const double ratio = static_cast<double>(st_std.page_stride_bytes) / static_cast<double>(st_lkv.page_stride_bytes);
        CHECK_TRUE(std::fabs(ratio - 10.0) < 1e-6, "LastKV donor VmmPagedBlockPool must be exact 10.0x smaller per page!");
        std::printf("  [G4a] Real VmmPagedBlockPool K4V4 page_stride: std=%zu B vs lastkv=%zu B (exact %.1fx smaller!)\n",
                    st_std.page_stride_bytes, st_lkv.page_stride_bytes, ratio);
    }

    // 2) Batched parity test at c = 1, 8, 32 + NaN-poisoned dummy rows across ALL 5 KV formats!
    std::mt19937 rng(202632);
    std::normal_distribution<float> nd(0.0f, 0.22f), wnd(0.0f, 0.07f);
    auto mk_bf16 = [&](size_t n, std::normal_distribution<float>& dist, std::vector<float>& f_out) {
        f_out.resize(n);
        std::vector<__nv_bfloat16> b(n);
        for (size_t i = 0; i < n; ++i) { b[i] = __float2bfloat16(dist(rng)); f_out[i] = __bfloat162float(b[i]); }
        return b;
    };

    std::vector<float> ra_f(2 * 2 * HALF_R), rb_f(2 * 2 * HALF_R);
    for (size_t i = 0; i < ra_f.size(); ++i) { ra_f[i] = nd(rng); rb_f[i] = nd(rng); }
    std::vector<float> mkn_f, mv_f, dq1_f, dq3_f, dq2_f, do1_f, doq_f, do2_f;
    auto mkn_b = mk_bf16(2 * NOPE_D * (2 * NOPE_D), wnd, mkn_f);
    auto mv_b  = mk_bf16(2 * (2 * D) * D, wnd, mv_f);
    auto dq1_b = mk_bf16(Hq * NOPE_D * R, wnd, dq1_f);
    auto dq3_b = mk_bf16(Hq * NOPE_D * R, wnd, dq3_f);
    auto dq2_b = mk_bf16(Hq * R * (2 * NOPE_D), wnd, dq2_f);
    auto do1_b = mk_bf16(Hq * (2 * D) * R, wnd, do1_f);
    auto doq_b = mk_bf16(Hq * NOPE_D * R, wnd, doq_f);
    auto do2_b = mk_bf16(Hq * R * D, wnd, do2_f);

    float *dRa, *dRb;
    __nv_bfloat16 *dMkn, *dMv, *dDq1, *dDq3, *dDq2, *dDo1, *dDoq, *dDo2;
    CHECK_CUDA(cudaMalloc(&dRa, ra_f.size() * 4));  CHECK_CUDA(cudaMemcpy(dRa, ra_f.data(), ra_f.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dRb, rb_f.size() * 4));  CHECK_CUDA(cudaMemcpy(dRb, rb_f.data(), rb_f.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dMkn, mkn_b.size() * 2));CHECK_CUDA(cudaMemcpy(dMkn, mkn_b.data(), mkn_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dMv,  mv_b.size() * 2)); CHECK_CUDA(cudaMemcpy(dMv,  mv_b.data(),  mv_b.size() * 2,  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDq1, dq1_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDq1, dq1_b.data(), dq1_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDq3, dq3_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDq3, dq3_b.data(), dq3_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDq2, dq2_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDq2, dq2_b.data(), dq2_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDo1, do1_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDo1, do1_b.data(), do1_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDoq, doq_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDoq, doq_b.data(), doq_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dDo2, do2_b.size() * 2));CHECK_CUDA(cudaMemcpy(dDo2, do2_b.data(), do2_b.size() * 2, cudaMemcpyHostToDevice));

    LastKvAdapterDesc ad{};
    ad.cross_head = true; ad.has_dyn = true; ad.dyn_rank = R; ad.rope_dim = 64; ad.nope_dim = 192;
    ad.mk_rope_a = dRa; ad.mk_rope_b = dRb; ad.mk_nope = dMkn; ad.mv = dMv;
    ad.dynq_w1 = dDq1; ad.dynq_w3 = dDq3; ad.dynq_w2 = dDq2;
    ad.dyno_w1 = dDo1; ad.dyno_wq = dDoq; ad.dyno_w2 = dDo2;

    LastKvZoneConfig zone{};
    zone.chunk_size = 16; zone.sink_tokens = 8; zone.prev_chunk_mode = 1;
    zone.donor_after_consumer = true; zone.own_cap_pages = 2;

    const int max_hist = 64;
    std::vector<int> slot_pos(kMaxSlots);
    std::vector<std::vector<float>> slot_Ko_f(kMaxSlots), slot_Vo_f(kMaxSlots), slot_Kd_f(kMaxSlots), slot_Vd_f(kMaxSlots);
    std::vector<std::vector<__nv_bfloat16>> slot_Ko(kMaxSlots), slot_Vo(kMaxSlots), slot_Kd(kMaxSlots), slot_Vd(kMaxSlots);
    for (int s = 0; s < kMaxSlots; ++s) {
        slot_pos[s] = 24 + ((s * 7) % 36);
        slot_Ko[s] = mk_bf16(max_hist * Hkv * D, nd, slot_Ko_f[s]);
        slot_Vo[s] = mk_bf16(max_hist * Hkv * D, nd, slot_Vo_f[s]);
        slot_Kd[s] = mk_bf16(max_hist * Hkv * D, nd, slot_Kd_f[s]);
        slot_Vd[s] = mk_bf16(max_hist * Hkv * D, nd, slot_Vd_f[s]);
    }

    constexpr int kMaxB = 36;
    std::vector<float> hQ_f, hG_f;
    auto hQ = mk_bf16(kMaxB * Hq * D, nd, hQ_f);
    auto hG = mk_bf16(kMaxB * Hq * D, nd, hG_f);
    // Poison dummy rows [32..35] with quiet_NaN in BOTH Q and Gate to prove H2 NaN isolation!
    const __nv_bfloat16 nan_bf16 = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
    for (int r = 32; r < kMaxB; ++r) {
        for (int i = 0; i < Hq * D; ++i) {
            hQ[r * Hq * D + i] = nan_bf16;
            hG[r * Hq * D + i] = nan_bf16;
        }
    }
    __nv_bfloat16 *dQ, *dG, *dY;
    CHECK_CUDA(cudaMalloc(&dQ, hQ.size() * 2)); CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dG, hG.size() * 2)); CHECK_CUDA(cudaMemcpy(dG, hG.data(), hG.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dY, kMaxB * Hq * D * 2));

    LastKvScratchView ws{};
    ws.max_T = kMaxB; ws.dec_T_cap = 32; ws.splits_cap = 8;
    CHECK_CUDA(cudaMalloc(&ws.q_hi0,   kMaxB * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.q_hi1,   kMaxB * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.qn_u,    kMaxB * Hq * NOPE_D * 2));
    CHECK_CUDA(cudaMalloc(&ws.qn_flat, kMaxB * Hq * 2 * NOPE_D * 4));
    CHECK_CUDA(cudaMalloc(&ws.out_own, kMaxB * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.out_h0,  kMaxB * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.out_h1,  kMaxB * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&ws.part_own, ws.splits_cap * ws.dec_T_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_h0,  ws.splits_cap * ws.dec_T_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_h1,  ws.splits_cap * ws.dec_T_cap * Hq * D * 4));
    CHECK_CUDA(cudaMalloc(&ws.part_lse, ws.splits_cap * ws.dec_T_cap * Hq * 4));

    auto cpu_ref_row = [&](int r, int s, int q_pos, const LastKvZoneConfig& zcfg,
                           const std::vector<float>& Ko_f, const std::vector<float>& Vo_f,
                           const std::vector<float>& Kd_f, const std::vector<float>& Vd_f) {
        (void)s;
        std::vector<float> out(Hq * D, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int own_cut = (zcfg.chunk_size > 0) ? std::max(q_pos - zcfg.chunk_size + 1, 0) : (q_pos + 1);
        for (int hq = 0; hq < Hq; ++hq) {
            const int o_kv = hq / G;
            const float* qr = hQ_f.data() + (r * Hq + hq) * D;
            float ss_qn = 0.0f;
            for (int i = 0; i < NOPE_D; ++i) ss_qn += qr[ROPE_D + i] * qr[ROPE_D + i];
            const float inv_qn = 1.0f / std::sqrt(ss_qn / NOPE_D + 1e-6f);
            std::vector<float> qnu(NOPE_D);
            for (int i = 0; i < NOPE_D; ++i) qnu[i] = bf16_round(qr[ROPE_D + i] * inv_qn);
            std::vector<float> qnf(2 * NOPE_D, 0.0f);
            for (int k = 0; k < NOPE_D; ++k)
                for (int c = 0; c < 2 * NOPE_D; ++c)
                    qnf[c] += qr[ROPE_D + k] * mkn_f[(o_kv * NOPE_D + k) * (2 * NOPE_D) + c];
            std::vector<float> act(R, 0.0f);
            for (int ri = 0; ri < R; ++ri) {
                float h1 = 0.0f, h3 = 0.0f;
                for (int k = 0; k < NOPE_D; ++k) {
                    h1 += qnu[k] * dq1_f[(hq * NOPE_D + k) * R + ri];
                    h3 += qnu[k] * dq3_f[(hq * NOPE_D + k) * R + ri];
                }
                act[ri] = silu_cpu(h1) * h3;
            }
            float ss_f = 0.0f; for (float v : qnf) ss_f += v * v;
            const float qn_rms = std::sqrt(ss_f / (2 * NOPE_D) + 1e-6f);
            for (int c = 0; c < 2 * NOPE_D; ++c) {
                float dq = 0.0f;
                for (int ri = 0; ri < R; ++ri) dq += act[ri] * dq2_f[(hq * R + ri) * (2 * NOPE_D) + c];
                qnf[c] += std::tanh(std::max(-20.0f, std::min(20.0f, dq))) * qn_rms;
            }
            std::vector<float> qh0(D), qh1(D);
            for (int f = 0; f < HALF_R; ++f) {
                float q0 = qr[f], q1 = qr[HALF_R + f];
                float a0 = ra_f[(0 * 2 + o_kv) * HALF_R + f], b0 = rb_f[(0 * 2 + o_kv) * HALF_R + f];
                float a1 = ra_f[(1 * 2 + o_kv) * HALF_R + f], b1 = rb_f[(1 * 2 + o_kv) * HALF_R + f];
                qh0[f] = bf16_round(a0 * q0 + b0 * q1); qh0[HALF_R + f] = bf16_round(-b0 * q0 + a0 * q1);
                qh1[f] = bf16_round(a1 * q0 + b1 * q1); qh1[HALF_R + f] = bf16_round(-b1 * q0 + a1 * q1);
            }
            for (int i = 0; i < NOPE_D; ++i) { qh0[ROPE_D + i] = bf16_round(qnf[i]); qh1[ROPE_D + i] = bf16_round(qnf[NOPE_D + i]); }

            std::vector<float> sc(q_pos + 1);
            std::vector<bool> cur_f(q_pos + 1);
            float mx = -1e30f;
            for (int p = 0; p <= q_pos; ++p) {
                bool cur = (zcfg.own_cap_pages > 0) &&
                           ((p >= own_cut) || (zcfg.donor_after_consumer && p >= q_pos) || (p < zcfg.sink_tokens));
                cur_f[p] = cur;
                float sv = 0.0f;
                if (cur) { for (int d = 0; d < D; ++d) sv += qr[d] * Ko_f[(p * Hkv + o_kv) * D + d]; }
                else { for (int d = 0; d < D; ++d) sv += qh0[d] * Kd_f[(p * Hkv + 0) * D + d] + qh1[d] * Kd_f[(p * Hkv + 1) * D + d]; }
                sc[p] = sv * scale;
                mx = std::max(mx, sc[p]);
            }
            float z = 0.0f;
            for (float& v : sc) { v = std::exp(v - mx); z += v; }
            std::vector<float> o_own(D, 0.0f), oh(2 * D, 0.0f);
            for (int p = 0; p <= q_pos; ++p) {
                float pr = sc[p] / z;
                if (cur_f[p]) { for (int d = 0; d < D; ++d) o_own[d] += pr * Vo_f[(p * Hkv + o_kv) * D + d]; }
                else { for (int d = 0; d < D; ++d) { oh[d] += pr * Vd_f[(p * Hkv + 0) * D + d]; oh[D + d] += pr * Vd_f[(p * Hkv + 1) * D + d]; } }
            }
            for (float& v : o_own) v = bf16_round(v);
            for (float& v : oh)    v = bf16_round(v);
            std::vector<float> olin(D, 0.0f);
            for (int k = 0; k < 2 * D; ++k) for (int d = 0; d < D; ++d) olin[d] += oh[k] * mv_f[(o_kv * 2 * D + k) * D + d];
            float ss_oh = 0.0f, ss_ol = 0.0f;
            for (float v : oh) ss_oh += v * v;
            for (float v : olin) ss_ol += v * v;
            const float inv_oh = 1.0f / std::sqrt(ss_oh / (2 * D) + 1e-6f);
            const float ol_rms = std::sqrt(ss_ol / D + 1e-6f);
            std::vector<float> gact(R, 0.0f);
            for (int ri = 0; ri < R; ++ri) {
                float g1 = 0.0f, gq = 0.0f;
                for (int k = 0; k < 2 * D; ++k) g1 += (oh[k] * inv_oh) * do1_f[(hq * 2 * D + k) * R + ri];
                for (int k = 0; k < NOPE_D; ++k) gq += qnu[k] * doq_f[(hq * NOPE_D + k) * R + ri];
                gact[ri] = silu_cpu(g1) * gq;
            }
            for (int d = 0; d < D; ++d) {
                float dv = 0.0f;
                for (int ri = 0; ri < R; ++ri) dv += gact[ri] * do2_f[(hq * R + ri) * D + d];
                float comb = o_own[d] + olin[d] + std::tanh(std::max(-20.0f, std::min(20.0f, dv))) * ol_rms;
                out[hq * D + d] = comb * sigmoid_cpu(hG_f[(r * Hq + hq) * D + d]);
            }
        }
        return out;
    };

    const LastKvStorageKind fmts[5] = {LastKvStorageKind::BF16, LastKvStorageKind::K8V8, LastKvStorageKind::K4V4, LastKvStorageKind::NVFP4, LastKvStorageKind::DEFECT};
    const char* names[5] = {"BF16", "K8V8", "K4V4", "NVFP4", "DEFECT"};
    const float min_cos[5] = {0.9998f, 0.9990f, 0.975f, 0.985f, 0.85f};

    __nv_bfloat16 *dTmpK, *dTmpV;
    CHECK_CUDA(cudaMalloc(&dTmpK, max_hist * Hkv * D * 2));
    CHECK_CUDA(cudaMalloc(&dTmpV, max_hist * Hkv * D * 2));
    int32_t *dR2S, *dPosB;
    CHECK_CUDA(cudaMalloc(&dR2S, kMaxB * 4));
    CHECK_CUDA(cudaMalloc(&dPosB, kMaxB * 4));

    // Shared scatter inputs for all-5-format quantized `launch_qwen4_batch_lastkv_own_ring_scatter` check
    constexpr int kScN = 16;
    std::vector<float> hQG_sc_f, hKV_sc_f, hGam(D, 1.0f);
    auto hQG_sc = mk_bf16(kScN * 2 * Hq * D, nd, hQG_sc_f);
    auto hKV_sc = mk_bf16(kScN * 2 * Hkv * D, nd, hKV_sc_f);
    __nv_bfloat16 *dQG_sc, *dKV_sc, *dQ_sc;
    float* dGam;
    CHECK_CUDA(cudaMalloc(&dQG_sc, hQG_sc.size() * 2)); CHECK_CUDA(cudaMemcpy(dQG_sc, hQG_sc.data(), hQG_sc.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dKV_sc, hKV_sc.size() * 2)); CHECK_CUDA(cudaMemcpy(dKV_sc, hKV_sc.data(), hKV_sc.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&dQ_sc, kScN * Hq * D * 2));
    CHECK_CUDA(cudaMalloc(&dGam, D * 4)); CHECK_CUDA(cudaMemcpy(dGam, hGam.data(), D * 4, cudaMemcpyHostToDevice));
    // CPU reference post-RMSNorm+IMRoPE(64) K and V for the kScN scattered tokens (slot 0, pos 0..kScN-1)
    std::vector<float> sc_K_ref(kScN * Hkv * D), sc_V_ref(kScN * Hkv * D);
    for (int t = 0; t < kScN; ++t) {
        for (int h = 0; h < Hkv; ++h) {
            const float* ks = hKV_sc_f.data() + (t * 2 * Hkv + h) * D;
            const float* vs = hKV_sc_f.data() + (t * 2 * Hkv + Hkv + h) * D;
            double ss = 0.0;
            for (int i = 0; i < D; ++i) ss += static_cast<double>(ks[i]) * ks[i];
            const double inv = 1.0 / std::sqrt(ss / D + 1e-6);
            std::vector<double> nk(D);
            for (int i = 0; i < D; ++i) nk[i] = ks[i] * inv;
            for (int i = 0; i < D; ++i) {
                double v = nk[i];
                if (i < 64) {
                    int pi = (i < 32) ? i : (i - 32);
                    double ang = static_cast<double>(t) * std::pow(10000000.0, -2.0 * pi / 64.0);
                    double cs = std::cos(ang), sn = std::sin(ang);
                    v = (i < 32) ? (nk[pi] * cs - nk[pi + 32] * sn) : (nk[pi + 32] * cs + nk[pi] * sn);
                }
                sc_K_ref[(t * Hkv + h) * D + i] = static_cast<float>(v);
                sc_V_ref[(t * Hkv + h) * D + i] = vs[i];
            }
        }
    }

    for (int fi = 0; fi < 5; ++fi) {
        const auto kind = fmts[fi];
        optc::VmmPagedBlockPool donor_pool;
        auto pcfg = optc::build_lastkv_donor_paged_pool_config(q4_lkv, kind, kMaxSlots, 2, kMaxSlots, 0, false, true);
        CHECK_TRUE(donor_pool.init(pcfg), "donor_pool init failed");

        size_t sub0_pb = 0, sub1_pb = 0;
        optc::lastkv_kv_page_sub_bytes(kind, D, Hkv, 512, sub0_pb, sub1_pb);
        const size_t own_sub0_al = optc::paged_kv_align_up(sub0_pb);
        const size_t own_page_al = own_sub0_al + optc::paged_kv_align_up(sub1_pb);
        uint8_t* dOwnContig = nullptr;
        CHECK_CUDA(cudaMalloc(&dOwnContig, static_cast<size_t>(kMaxSlots) * zone.own_cap_pages * own_page_al));
        CHECK_CUDA(cudaMemset(dOwnContig, 0, static_cast<size_t>(kMaxSlots) * zone.own_cap_pages * own_page_al));
        LastKvBatchOwnRingView own_ring{};
        own_ring.kind = kind;
        own_ring.sub0_base = dOwnContig;
        own_ring.sub1_base = (sub1_pb > 0) ? (dOwnContig + own_sub0_al) : nullptr;
        own_ring.max_slots = kMaxSlots; own_ring.own_cap_pages = zone.own_cap_pages;
        own_ring.sink_pages = 1; own_ring.window_pages = 1;
        own_ring.sub0_page_bytes = own_page_al; own_ring.sub1_page_bytes = own_page_al;

        std::vector<int> slot_order(kMaxSlots);
        for (int i = 0; i < kMaxSlots; ++i) slot_order[i] = (i * 13 + 5) % kMaxSlots;
        for (int s : slot_order) {
            std::vector<int32_t> pages;
            CHECK_TRUE(donor_pool.alloc_pages_for_slot(s, 1, pages), "alloc donor page");
            CHECK_TRUE(donor_pool.sync_slot_block_table_to_device(s, nullptr), "sync bt");
        }
        const auto pool_v = make_batch_paged_pool_view(donor_pool.device_view(), kind, 0);
        optc::kernels::qsa_lastkv::LastKvBatchPagedPoolDesc k_pool{};
        k_pool.kind = static_cast<optc::kernels::qsa_lastkv::LastKvStorageKind>(pool_v.kind);
        k_pool.pool_base = pool_v.pool_base; k_pool.d_block_tables = pool_v.d_block_tables;
        k_pool.bt_stride = pool_v.bt_stride; k_pool.max_slots = pool_v.max_slots;
        k_pool.num_layers = pool_v.num_layers; k_pool.donor_pool_layer = 0;
        k_pool.page_stride_bytes = pool_v.page_stride_bytes; k_pool.layer_stride_bytes = pool_v.layer_stride_bytes;
        k_pool.sub0_offset = pool_v.sub0_offset; k_pool.sub1_offset = pool_v.sub1_offset;

        std::vector<int32_t> hOwnBt(kMaxSlots * 2, -1);
        for (int s = 0; s < kMaxSlots; ++s) { hOwnBt[s * 2 + 0] = s * zone.own_cap_pages; hOwnBt[s * 2 + 1] = s * zone.own_cap_pages + 1; }
        int32_t* dOwnBt = nullptr;
        CHECK_CUDA(cudaMalloc(&dOwnBt, hOwnBt.size() * 4));
        CHECK_CUDA(cudaMemcpy(dOwnBt, hOwnBt.data(), hOwnBt.size() * 4, cudaMemcpyHostToDevice));
        optc::kernels::qsa_lastkv::LastKvBatchPagedPoolDesc k_own_p{};
        k_own_p.kind = k_pool.kind; k_own_p.pool_base = dOwnContig; k_own_p.d_block_tables = dOwnBt;
        k_own_p.bt_stride = 2; k_own_p.max_slots = kMaxSlots; k_own_p.num_layers = 1;
        k_own_p.page_stride_bytes = own_page_al; k_own_p.layer_stride_bytes = own_page_al;
        k_own_p.sub0_offset = 0; k_own_p.sub1_offset = own_sub0_al;

        for (int s = 0; s < kMaxSlots; ++s) {
            CHECK_CUDA(cudaMemcpy(dTmpK, slot_Kd[s].data(), slot_Kd[s].size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dTmpV, slot_Vd[s].data(), slot_Vd[s].size() * 2, cudaMemcpyHostToDevice));
            scatter_slot_donor_into_pool_kernel<<<dim3(max_hist / 4, Hkv), 32>>>(dTmpK, dTmpV, k_pool, s, max_hist, Hkv);

            CHECK_CUDA(cudaMemcpy(dTmpK, slot_Ko[s].data(), slot_Ko[s].size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dTmpV, slot_Vo[s].data(), slot_Vo[s].size() * 2, cudaMemcpyHostToDevice));
            scatter_slot_donor_into_pool_kernel<<<dim3(max_hist / 4, Hkv), 32>>>(dTmpK, dTmpV, k_own_p, s, max_hist, Hkv);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        cudaFree(dOwnBt);

        // Test c = 1 (split-K=8), c = 8 + 4 NaN-dummy (B=12, split-K=8!), and c = 32 + 4 NaN-dummy (B=36, split-K=1!)
        for (int c_test : {1, 8, 32}) {
            const bool add_nan_dummy = (c_test == 8 || c_test == 32);
            const int B_tok = add_nan_dummy ? (c_test + 4) : c_test;
            const int q_row_off = (c_test == 8) ? 24 : 0; // rows [24..31] valid, [32..35] NaN-poisoned!
            std::vector<int32_t> hR2S(B_tok, -1), hPosB(B_tok, 0);
            for (int r = 0; r < c_test; ++r) { hR2S[r] = r; hPosB[r] = slot_pos[r]; }
            CHECK_CUDA(cudaMemcpy(dR2S, hR2S.data(), B_tok * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dPosB, hPosB.data(), B_tok * 4, cudaMemcpyHostToDevice));

            launch_qwen4_batch_lastkv_consumer_attention(
                dQ + static_cast<size_t>(q_row_off) * Hq * D, own_ring, pool_v, ad, zone, ws,
                dR2S, dPosB, nullptr, nullptr, 0,
                dG + static_cast<size_t>(q_row_off) * Hq * D, Hq * D, dY, B_tok, Hq, Hkv, false);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hY_b(B_tok * Hq * D);
            CHECK_CUDA(cudaMemcpy(hY_b.data(), dY, hY_b.size() * 2, cudaMemcpyDeviceToHost));
            float worst_cos = 1.0f;
            for (int r = 0; r < c_test; ++r) {
                std::vector<float> got(Hq * D);
                for (int i = 0; i < Hq * D; ++i) got[i] = __bfloat162float(hY_b[r * Hq * D + i]);
                const auto ref = cpu_ref_row(q_row_off + r, hR2S[r], hPosB[r], zone,
                                             slot_Ko_f[hR2S[r]], slot_Vo_f[hR2S[r]],
                                             slot_Kd_f[hR2S[r]], slot_Vd_f[hR2S[r]]);
                worst_cos = std::min(worst_cos, cosine_sim(ref, got));
            }
            for (int r = c_test; r < B_tok; ++r) {
                for (int i = 0; i < Hq * D; ++i) {
                    const float v = __bfloat162float(hY_b[r * Hq * D + i]);
                    CHECK_TRUE(std::isfinite(v) && std::fabs(v) < 1e-6f,
                               "NaN-poisoned dummy padded row must produce exact finite 0.0");
                }
            }
            CHECK_TRUE(worst_cos >= min_cos[fi], "Batched Paged-KV LastKV parity failed");
            if (c_test == 32) {
                std::printf("  [G4b] Qwen4 Batched LastKV %6s (c=1,8+4NaN,32+4NaN): worst_row_cos=%.6f\n", names[fi], worst_cos);
            }
        }

        // Quantized `launch_qwen4_batch_lastkv_own_ring_scatter` across ALL 5 KV formats!
        // Scatter kScN=16 tokens into slot 0 (pos 0..15) and read back via all-own batched attention at pos=15!
        {
            CHECK_CUDA(cudaMemset(dOwnContig, 0, static_cast<size_t>(zone.own_cap_pages) * own_page_al));
            std::vector<int32_t> hR2S_sc(kScN, 0), hPos_sc(kScN);
            for (int t = 0; t < kScN; ++t) hPos_sc[t] = t;
            CHECK_CUDA(cudaMemcpy(dR2S, hR2S_sc.data(), kScN * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dPosB, hPos_sc.data(), kScN * 4, cudaMemcpyHostToDevice));
            launch_qwen4_batch_lastkv_own_ring_scatter(
                dQG_sc, dKV_sc, dQ_sc, dGam, dGam, own_ring, dR2S, dPosB,
                kScN, Hq, Hkv, 10000000.0f, 1e-6f);

            int32_t r0 = 0, p15 = kScN - 1;
            CHECK_CUDA(cudaMemcpy(dR2S, &r0, 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dPosB, &p15, 4, cudaMemcpyHostToDevice));
            LastKvZoneConfig all_own_zone = zone;
            all_own_zone.chunk_size = 32; all_own_zone.sink_tokens = 32;
            launch_qwen4_batch_lastkv_consumer_attention(
                dQ, own_ring, pool_v, ad, all_own_zone, ws, dR2S, dPosB, nullptr, nullptr, 0,
                dG, Hq * D, dY, 1, Hq, Hkv, false);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hY_sc_b(Hq * D);
            CHECK_CUDA(cudaMemcpy(hY_sc_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
            std::vector<float> got_sc(Hq * D);
            for (int i = 0; i < Hq * D; ++i) got_sc[i] = __bfloat162float(hY_sc_b[i]);
            const auto ref_sc = cpu_ref_row(0, 0, kScN - 1, all_own_zone, sc_K_ref, sc_V_ref, sc_K_ref, sc_V_ref);
            const float cs_sc = cosine_sim(ref_sc, got_sc);
            CHECK_TRUE(cs_sc >= min_cos[fi], "Quantized own_ring_scatter readback parity failed");
            std::printf("  [G4c] Qwen4 own_ring_scatter -> readback %6s: cos=%.6f\n", names[fi], cs_sc);
        }

        // Pure-donor batched mode (`own_cap_pages == 0`, `sub0_base == nullptr`) + CUDA Graph capture/replay (BF16)
        if (kind == LastKvStorageKind::BF16) {
            // Pure-donor batched check at c=8 + 2 NaN-poisoned dummy rows (rows 32..33 via slice at offset 26..35)
            LastKvBatchOwnRingView empty_ring{};
            empty_ring.kind = kind;
            LastKvZoneConfig pure_zone{};
            pure_zone.chunk_size = 0; pure_zone.sink_tokens = 0; pure_zone.donor_after_consumer = false; pure_zone.own_cap_pages = 0;
            const int B_pd = 10; // rows 0..7 real, 8..9 dummy (-1)
            std::vector<int32_t> hR2S_pd(B_pd, -1), hPos_pd(B_pd, 0);
            for (int r = 0; r < 8; ++r) { hR2S_pd[r] = r; hPos_pd[r] = slot_pos[r]; }
            CHECK_CUDA(cudaMemcpy(dR2S, hR2S_pd.data(), B_pd * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dPosB, hPos_pd.data(), B_pd * 4, cudaMemcpyHostToDevice));
            launch_qwen4_batch_lastkv_consumer_attention(
                dQ, empty_ring, pool_v, ad, pure_zone, ws, dR2S, dPosB, nullptr, nullptr, 0,
                dG, Hq * D, dY, B_pd, Hq, Hkv, false);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hY_pd(B_pd * Hq * D);
            CHECK_CUDA(cudaMemcpy(hY_pd.data(), dY, hY_pd.size() * 2, cudaMemcpyDeviceToHost));
            float worst_pd = 1.0f;
            for (int r = 0; r < 8; ++r) {
                std::vector<float> got(Hq * D);
                for (int i = 0; i < Hq * D; ++i) got[i] = __bfloat162float(hY_pd[r * Hq * D + i]);
                worst_pd = std::min(worst_pd, cosine_sim(
                    cpu_ref_row(r, r, slot_pos[r], pure_zone, slot_Ko_f[r], slot_Vo_f[r], slot_Kd_f[r], slot_Vd_f[r]), got));
            }
            CHECK_TRUE(worst_pd > 0.9998f, "Pure-donor batched LastKV parity failed");
            std::printf("  [G4d] Qwen4 Batched pure-donor (own_cap_pages=0, c=8+2dummy): worst_cos=%.6f\n", worst_pd);

            // CUDA Graph capture (slots 0..7, pos=4) -> replay (slots 16..23, advanced positions)
            // Restore slot 0's own_ring pages before replay test
            {
                cudaStream_t gst; CHECK_CUDA(cudaStreamCreate(&gst));
                const int B_g = 8;
                std::vector<int32_t> hR2S_cap(B_g, 0), hPos_cap(B_g, 0);
                for (int r = 0; r < B_g; ++r) { hR2S_cap[r] = 1 + r; hPos_cap[r] = 4; }
                CHECK_CUDA(cudaMemcpy(dR2S, hR2S_cap.data(), B_g * 4, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dPosB, hPos_cap.data(), B_g * 4, cudaMemcpyHostToDevice));

                cudaGraph_t gr; cudaGraphExec_t ex;
                CHECK_CUDA(cudaStreamBeginCapture(gst, cudaStreamCaptureModeGlobal));
                launch_qwen4_batch_lastkv_consumer_attention(
                    dQ, own_ring, pool_v, ad, zone, ws, dR2S, dPosB, nullptr, nullptr, 0,
                    dG, Hq * D, dY, B_g, Hq, Hkv, false, gst);
                CHECK_CUDA(cudaStreamEndCapture(gst, &gr));
                CHECK_CUDA(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));

                std::vector<int32_t> hR2S_rep(B_g), hPos_rep(B_g);
                for (int r = 0; r < B_g; ++r) { hR2S_rep[r] = 16 + r; hPos_rep[r] = slot_pos[16 + r]; }
                CHECK_CUDA(cudaMemcpyAsync(dR2S, hR2S_rep.data(), B_g * 4, cudaMemcpyHostToDevice, gst));
                CHECK_CUDA(cudaMemcpyAsync(dPosB, hPos_rep.data(), B_g * 4, cudaMemcpyHostToDevice, gst));
                CHECK_CUDA(cudaGraphLaunch(ex, gst));
                CHECK_CUDA(cudaStreamSynchronize(gst));

                std::vector<__nv_bfloat16> hYg_b(B_g * Hq * D);
                CHECK_CUDA(cudaMemcpy(hYg_b.data(), dY, hYg_b.size() * 2, cudaMemcpyDeviceToHost));
                float worst_g = 1.0f;
                for (int r = 0; r < B_g; ++r) {
                    std::vector<float> got(Hq * D);
                    for (int i = 0; i < Hq * D; ++i) got[i] = __bfloat162float(hYg_b[r * Hq * D + i]);
                    const int s = hR2S_rep[r];
                    worst_g = std::min(worst_g, cosine_sim(
                        cpu_ref_row(r, s, hPos_rep[r], zone, slot_Ko_f[s], slot_Vo_f[s], slot_Kd_f[s], slot_Vd_f[s]), got));
                }
                CHECK_TRUE(worst_g > 0.9998f, "Batched LastKV CUDA Graph replay failed");
                std::printf("  [G4e] Qwen4 Batched LastKV CUDA Graph capture->replay(slots 16..23): worst_cos=%.6f\n", worst_g);
                cudaGraphExecDestroy(ex); cudaGraphDestroy(gr); cudaStreamDestroy(gst);
            }
        }

        cudaFree(dOwnContig);
    }

    // 3) Multi-page ring wrap test (`pos = 1560`: 4 logical pages [0,1,2,3] mapped into 3 ring pages:
    //    sink_pages=1 -> lp=0->phys 0; window_pages=2 -> lp=1->phys 1, lp=2->phys 2, lp=3->phys 1!)
    {
        constexpr int N_wrap = 1564; // 4 logical pages (lp=0..3), pos=1560 sits in lp=3 (wraps onto phys 1!)
        std::vector<float> wKo_f, wVo_f, wKd_f, wVd_f;
        auto wKo = mk_bf16(N_wrap * Hkv * D, nd, wKo_f);
        auto wVo = mk_bf16(N_wrap * Hkv * D, nd, wVo_f);
        auto wKd = mk_bf16(N_wrap * Hkv * D, nd, wKd_f);
        auto wVd = mk_bf16(N_wrap * Hkv * D, nd, wVd_f);

        optc::VmmPagedBlockPool wpool;
        auto wcfg = optc::build_lastkv_donor_paged_pool_config(q4_lkv, LastKvStorageKind::BF16, 4, 8, 8, 0, false, true);
        CHECK_TRUE(wpool.init(wcfg), "wrap donor_pool init failed");
        std::vector<int32_t> wpages;
        CHECK_TRUE(wpool.alloc_pages_for_slot(0, 4, wpages), "alloc 4 donor pages");
        CHECK_TRUE(wpool.sync_slot_block_table_to_device(0, nullptr), "sync wrap bt");
        const auto wpool_v = make_batch_paged_pool_view(wpool.device_view(), LastKvStorageKind::BF16, 0);

        size_t s0b = 0, s1b = 0;
        optc::lastkv_kv_page_sub_bytes(LastKvStorageKind::BF16, D, Hkv, 512, s0b, s1b);
        const size_t s0_al = optc::paged_kv_align_up(s0b);
        const size_t p_al = s0_al + optc::paged_kv_align_up(s1b);
        uint8_t* dWown = nullptr;
        CHECK_CUDA(cudaMalloc(&dWown, 3 * p_al));
        LastKvBatchOwnRingView wring{};
        wring.kind = LastKvStorageKind::BF16;
        wring.sub0_base = dWown; wring.sub1_base = dWown + s0_al;
        wring.max_slots = 1; wring.own_cap_pages = 3; wring.sink_pages = 1; wring.window_pages = 2;
        wring.sub0_page_bytes = p_al; wring.sub1_page_bytes = p_al;

        // Scatter all 1564 donor tokens into wpool (4 logical pages)
        __nv_bfloat16 *dWK, *dWV;
        CHECK_CUDA(cudaMalloc(&dWK, wKd.size() * 2)); CHECK_CUDA(cudaMalloc(&dWV, wVd.size() * 2));
        CHECK_CUDA(cudaMemcpy(dWK, wKd.data(), wKd.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dWV, wVd.data(), wVd.size() * 2, cudaMemcpyHostToDevice));
        optc::kernels::qsa_lastkv::LastKvBatchPagedPoolDesc wk_pool{};
        wk_pool.kind = optc::kernels::qsa_lastkv::LastKvStorageKind::BF16;
        wk_pool.pool_base = wpool_v.pool_base; wk_pool.d_block_tables = wpool_v.d_block_tables;
        wk_pool.bt_stride = wpool_v.bt_stride; wk_pool.max_slots = wpool_v.max_slots;
        wk_pool.num_layers = wpool_v.num_layers; wk_pool.donor_pool_layer = 0;
        wk_pool.page_stride_bytes = wpool_v.page_stride_bytes; wk_pool.layer_stride_bytes = wpool_v.layer_stride_bytes;
        wk_pool.sub0_offset = wpool_v.sub0_offset; wk_pool.sub1_offset = wpool_v.sub1_offset;
        scatter_slot_donor_into_pool_kernel<<<dim3(N_wrap / 4, Hkv), 32>>>(dWK, dWV, wk_pool, 0, N_wrap, Hkv);

        // Upload own pages into 3-page ring (lp=0 -> phys 0 sink, lp=2 -> phys 2, lp=3 -> phys 1 wrapped!)
        auto upload_own_page = [&](int lp, int phys) {
            const int n_in_p = std::min(512, N_wrap - lp * 512);
            std::vector<__nv_bfloat16> kp(Hkv * 512 * D), vp(Hkv * 512 * D);
            for (int tp = 0; tp < n_in_p; ++tp) {
                const int pos = lp * 512 + tp;
                for (int h = 0; h < Hkv; ++h) {
                    std::memcpy(kp.data() + (h * 512 + tp) * D, wKo.data() + (pos * Hkv + h) * D, D * 2);
                    std::memcpy(vp.data() + (h * 512 + tp) * D, wVo.data() + (pos * Hkv + h) * D, D * 2);
                }
            }
            CHECK_CUDA(cudaMemcpy(dWown + phys * p_al,         kp.data(), kp.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dWown + phys * p_al + s0_al, vp.data(), vp.size() * 2, cudaMemcpyHostToDevice));
        };
        upload_own_page(0, 0);
        upload_own_page(2, 2);
        upload_own_page(3, 1);

        LastKvZoneConfig wzone{};
        // window_pages=2 => max non-aliasing chunk_size = 512; chunk_size=300 @ pos=1560 gives
        // own_cut=1261 (lp=2->phys 2) through pos=1560 (lp=3->wrapped phys 1) + sink [0..255] (lp=0->phys 0),
        // with donor spanning [256..1260] across lp=0,1,2!
        wzone.chunk_size = 300;
        wzone.sink_tokens = 256;
        wzone.prev_chunk_mode = 1;
        wzone.donor_after_consumer = true;
        wzone.own_cap_pages = 3;

        int32_t r0 = 0, p_wrap = 1560;
        CHECK_CUDA(cudaMemcpy(dR2S, &r0, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dPosB, &p_wrap, 4, cudaMemcpyHostToDevice));
        launch_qwen4_batch_lastkv_consumer_attention(
            dQ, wring, wpool_v, ad, wzone, ws, dR2S, dPosB, nullptr, nullptr, 0,
            dG, Hq * D, dY, 1, Hq, Hkv, false);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hYw_b(Hq * D);
        CHECK_CUDA(cudaMemcpy(hYw_b.data(), dY, Hq * D * 2, cudaMemcpyDeviceToHost));
        std::vector<float> got_w(Hq * D);
        for (int i = 0; i < Hq * D; ++i) got_w[i] = __bfloat162float(hYw_b[i]);
        const auto ref_w = cpu_ref_row(0, 0, p_wrap, wzone, wKo_f, wVo_f, wKd_f, wVd_f);
        const float cs_w = cosine_sim(ref_w, got_w);
        std::printf("  [G4f] Qwen4 Batched multi-page ring wrap (pos=1560, 4->3 pages, sink+wrap+donor): cos=%.6f\n", cs_w);
        CHECK_TRUE(cs_w > 0.9998f, "Multi-page batched ring wrap (pos=1560, 4 logical -> 3 ring pages) failed");

        cudaFree(dWK); cudaFree(dWV); cudaFree(dWown);
    }

    std::printf("[PASS] Test G4: Qwen4 Batched Paged-KV LastKV (10x pool, NaN-dummy, all 5 formats + scatter, pure-donor, ring-wrap, CUDA Graph) OK\n");
    cudaFree(dQG_sc); cudaFree(dKV_sc); cudaFree(dQ_sc); cudaFree(dGam);
    cudaFree(dTmpK); cudaFree(dTmpV); cudaFree(dR2S); cudaFree(dPosB);
    cudaFree(dRa); cudaFree(dRb); cudaFree(dMkn); cudaFree(dMv);
    cudaFree(dDq1); cudaFree(dDq3); cudaFree(dDq2); cudaFree(dDo1); cudaFree(dDoq); cudaFree(dDo2);
    cudaFree(dQ); cudaFree(dG); cudaFree(dY);
    cudaFree(ws.q_hi0); cudaFree(ws.q_hi1); cudaFree(ws.qn_u); cudaFree(ws.qn_flat);
    cudaFree(ws.out_own); cudaFree(ws.out_h0); cudaFree(ws.out_h1);
    cudaFree(ws.part_own); cudaFree(ws.part_h0); cudaFree(ws.part_h1); cudaFree(ws.part_lse);
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool cpu_only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
        }

        test_cpu_4model_fleet_contracts();
        test_cpu_batched_pool_collapse_math();

        if (cpu_only) {
            std::printf("[ALL PASS] test_lastkv_kernels (--cpu-only: 2/2 CPU suites passed)\n");
            return 0;
        }

        test_gpu_muse_128_0_and_128_128();
        test_gpu_nano_256_0_and_flash_next_256_64();
        test_gpu_qwen4_batched_paged_lastkv();
        std::printf("[ALL PASS] test_lastkv_kernels (CPU + all 4-model GPU fleet & batched paged-KV suites passed)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] Uncaught std::exception: %s\n", e.what());
        return 1;
    }
}
