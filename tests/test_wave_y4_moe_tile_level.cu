// Wave Y4c — MoE Prefill BM=128 First-Touch Tile Leveling & 3-Stage GU Verification Suite
// Targets (`kernels/moe_nvfp4_tc_prefill.cuh`):
//   1. `build_moe_tc_tiles_bm128_level_y4_kernel` (`OPTC_MOE_TILE_LEVEL_Y4` = 0/1/2/3)
//      - mode 1: bit-reversed expert order (siblings contiguous)
//      - mode 2: bit-reversed + Bresenham tile-level merge of single-tile experts
//      - mode 3: bit-reversed + 4-tile-aligned Bresenham merge (preserves kGroupT=4 L2 swizzle)
//   2. `moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y4_3s_kernel` (`OPTC_MOE_GU_PREFILL_3S_Y4`)
//      - 3-stage cp.async ring (81.0 KB dynamic SMEM, wait<1>, 1 CTA/SM, 0B spills, bit-exact)
//
// Verifies:
//   - Register count, 0B local/spill bytes, SMEM footprint, active CTAs/SM
//   - Exact tile-set bijection across U in {1, 7, 63, 193, 255, 256, 300} and edge cases
//   - Bit-exact GU parity (`diff_bits == 0`) across modes 1/2/3, 3-stage GU, and H in {128,256,512,2048}
//   - Full GU+Down numerical parity (`cos >= 0.999999`)
//   - 10x CUDA Graph capture & replay determinism (`diff_bits == 0`)
//   - Interleaved Cold-L2 (192 MiB L2 flush) paired benchmarks at real shapes (E=256, K=8, H=2048, I=512)
//     across real baseline skewed routing (4 layers), hot-first skewed (spectral-like), random-ID Zipf, and uniform.
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas -v ^
//     -Xcompiler "/EHsc /utf-8 /bigobj" -Iinclude -Ikernels ^
//     tests\test_wave_y4_moe_tile_level.cu -o build\test_wave_y4_moe_tile_level.exe

#include "moe_nvfp4_tc_prefill.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_set>
#include <vector>

using namespace optc::kernels;

#define CK(call)                                                                             \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err__));                                         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

int g_failures = 0;

void check_gate(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("  [PASS] %s\n", msg);
    }
}

__global__ void y4c_l2_flush_kernel(uint4* __restrict__ p, size_t n, uint32_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        uint4 v = p[i];
        v.x ^= seed;
        p[i] = v;
    }
}

struct L2Flusher {
    uint4* buf = nullptr;
    size_t n_u4 = 0;
    uint32_t ctr = 1u;

    void init(size_t bytes = 192ULL * 1024 * 1024) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&buf, bytes));
        CK(cudaMemset(buf, 0x5A, bytes));
    }
    void destroy() {
        if (buf) cudaFree(buf);
        buf = nullptr;
    }
    void flush(cudaStream_t st = nullptr) {
        y4c_l2_flush_kernel<<<1024, 256, 0, st>>>(buf, n_u4, ctr++);
    }
};

__device__ __forceinline__ uint64_t y4c_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void fill_mxf4_rand_kernel(uint32_t* q4, uint8_t* s1, size_t n_g16, uint64_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t g = idx; g < n_g16; g += stride) {
        const uint64_t r0 = y4c_sm64(seed + g * 3ULL);
        const uint64_t r1 = y4c_sm64(seed + g * 3ULL + 1ULL);
        const uint64_t r2 = y4c_sm64(seed + g * 3ULL + 2ULL);
        q4[g * 2 + 0] = static_cast<uint32_t>(r0);
        q4[g * 2 + 1] = static_cast<uint32_t>(r1);
        const float sc = 0.05f + static_cast<float>(r2 & 0xFFFFu) * (0.25f / 65535.0f);
        s1[g] = __nv_fp8_e4m3(sc).__x;
    }
}

__global__ void fill_f32_rand_kernel(float* dst, size_t n, uint64_t seed, float lo, float hi) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t r = y4c_sm64(seed + i * 0xbf58476d1ce4e5b9ULL);
        dst[i] = lo + (static_cast<float>(r & 0xFFFFFFu) * (1.0f / 16777215.0f)) * (hi - lo);
    }
}

template <typename KernelT>
void check_kernel_attrs(const char* name, KernelT fn, int threads, size_t dyn_smem = 0) {
    if (dyn_smem > 0) {
        CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_smem)));
    }
    cudaFuncAttributes attr{};
    CK(cudaFuncGetAttributes(&attr, fn));
    int blocks_per_sm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, fn, threads, dyn_smem));
    std::printf("  %-52s | %3dT | regs=%3d | local=%4zuB | smem=%6zuB | %d CTAs/SM (%2d warps/SM)\n",
                name, threads, attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes + dyn_smem,
                blocks_per_sm, blocks_per_sm * (threads / 32));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "  [FAIL] %s has %zuB local spills!\n", name, attr.localSizeBytes);
        ++g_failures;
    }
}

size_t count_diff_bytes(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++d;
    return d;
}

double cosine_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t& diff_bits) {
    diff_bits = 0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++diff_bits;
        __nv_bfloat16 ba, bb;
        std::memcpy(&ba, &a[i], 2);
        std::memcpy(&bb, &b[i], 2);
        const double fa = __bfloat162float(ba);
        const double fb = __bfloat162float(bb);
        dot += fa * fb;
        na  += fa * fa;
        nb  += fb * fb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

// Real Qwen4-35B-A3B router prefill expert-hit counts (top-8), in original expert-ID order for 4 layers (L0, L2, L21, L39).
constexpr int kY4RealLayers = 4;
constexpr int kY4RealCounts[kY4RealLayers][256] = {
    {  // layer 0 (top64=71.9%)
        488, 6, 6330, 3211, 992, 3154, 0, 228, 2577, 488, 0, 1226, 1, 1020, 1, 388,
        18, 1658, 45, 0, 17, 7262, 2254, 1999, 0, 30926, 4925, 408, 7940, 12265, 14003, 9,
        4035, 6571, 1914, 54, 2203, 0, 239, 1165, 735, 2995, 470, 476, 6147, 0, 1104, 943,
        648, 3892, 1658, 11, 2801, 4293, 115, 1937, 4715, 3, 11, 2917, 2913, 2264, 3854, 3390,
        13, 14, 3106, 1415, 32, 1017, 24, 5902, 1523, 2336, 1346, 1, 7931, 5149, 2359, 4759,
        3251, 114, 0, 1881, 73, 1883, 42, 1, 301, 2516, 1879, 6614, 13444, 2807, 3, 7296,
        6934, 1178, 7, 1953, 4192, 5436, 1, 7240, 2957, 3772, 502, 476, 642, 5509, 7086, 9558,
        0, 2987, 646, 6, 1456, 7164, 1624, 5042, 32, 2033, 84, 246, 27, 98, 20658, 71,
        2602, 7919, 4945, 24, 3538, 340, 1878, 3303, 243, 2700, 3819, 905, 2255, 121, 5124, 4713,
        379, 2792, 10370, 220, 6898, 1404, 0, 3702, 8, 22, 15799, 1006, 1085, 474, 2462, 260,
        25, 7478, 4970, 17, 3172, 957, 691, 4758, 1831, 1949, 2977, 525, 285, 1291, 0, 200,
        1, 0, 435, 646, 1167, 6351, 1, 3354, 3847, 2064, 1892, 3266, 37639, 5202, 4, 2860,
        496, 9, 535, 9445, 0, 3825, 25, 3961, 3670, 3, 5607, 437, 23551, 7023, 948, 3130,
        18435, 238, 4776, 3720, 2959, 0, 2195, 1, 7999, 4626, 2136, 338, 7, 4166, 1908, 8,
        204, 6135, 5819, 6440, 66, 250, 851, 1203, 235, 246, 6806, 1405, 3824, 3, 1810, 120,
        2878, 953, 20, 1655, 1740, 6731, 0, 41, 0, 5870, 30, 58, 1175, 129, 1474, 6,
    },
    {  // layer 2 (top64=74.7%)
        66, 0, 481, 31, 466, 2714, 910, 25096, 4, 205, 4712, 6768, 1233, 7482, 5, 415,
        1189, 2791, 2, 372, 0, 209, 4946, 0, 388, 337, 226, 0, 2582, 39, 1621, 10918,
        53, 168, 0, 3787, 14627, 1028, 106, 4484, 1456, 2232, 3328, 1, 2, 3, 5136, 177,
        4922, 1930, 14, 132, 162, 11859, 12239, 49, 10, 5666, 0, 1, 0, 907, 62, 1073,
        3352, 5780, 0, 1172, 8192, 6852, 3, 360, 7, 168, 475, 7642, 4353, 1427, 6060, 45,
        5733, 737, 1903, 5991, 2999, 16105, 3727, 1619, 4, 6048, 265, 4354, 25, 0, 4975, 7964,
        507, 1126, 2441, 24, 5380, 1562, 6, 394, 3032, 738, 9015, 1876, 6364, 9, 1906, 4378,
        949, 3661, 20625, 3792, 0, 3032, 10, 11, 39, 3265, 3060, 3612, 7279, 4, 1541, 50,
        0, 11013, 1374, 154, 576, 3527, 254, 2903, 500, 1916, 63, 49, 1366, 3767, 1825, 1865,
        83, 3371, 2956, 7226, 3679, 2415, 19462, 1826, 497, 8744, 5754, 8100, 107, 3, 171, 1924,
        7801, 2428, 12333, 128, 5870, 391, 3213, 613, 560, 14, 1561, 1762, 12, 276, 137, 0,
        26, 10895, 1426, 6254, 1744, 12099, 4758, 61, 818, 6, 4276, 4194, 41, 1960, 27, 980,
        28, 2222, 17, 28, 45, 0, 3, 269, 5852, 10140, 2613, 243, 793, 1864, 58, 4,
        20, 2302, 117, 5262, 1064, 2166, 0, 24324, 13, 2701, 4413, 366, 6676, 5, 4767, 1359,
        11841, 2992, 214, 522, 0, 223, 3560, 56, 11186, 9735, 120, 1260, 2, 0, 2594, 2643,
        2603, 2824, 42, 271, 1, 6656, 727, 92, 2829, 3299, 9544, 7123, 2, 600, 12441, 2763,
    },
    {  // layer 21 (top64=81.2%)
        837, 336, 111, 2749, 6146, 90, 836, 547, 643, 813, 411, 1272, 149, 3486, 628, 0,
        292, 2610, 728, 617, 2230, 213, 133, 15, 136, 6, 35, 15, 107, 4165, 19, 1702,
        736, 926, 443, 401, 1051, 27120, 2818, 9438, 550, 694, 16827, 1068, 7753, 9, 6318, 105,
        89, 903, 14846, 20, 7, 129, 2853, 2999, 1725, 4327, 955, 769, 30, 270, 10, 117,
        212, 0, 1665, 7451, 13686, 966, 0, 47, 7370, 15415, 164, 972, 11, 2207, 3992, 1436,
        2311, 10468, 4216, 288, 2, 0, 49, 534, 887, 543, 178, 124, 5475, 924, 1582, 1403,
        998, 3896, 26, 14006, 13, 583, 1146, 3041, 5002, 440, 598, 443, 2142, 42, 7, 302,
        14987, 241, 764, 237, 2849, 18466, 18579, 7, 20, 92, 2826, 56, 2204, 534, 935, 13655,
        748, 575, 159, 2605, 6064, 12032, 0, 1646, 762, 820, 397, 423, 51, 2039, 1206, 1659,
        582, 9, 0, 0, 15447, 0, 6191, 89, 532, 1491, 5611, 3263, 196, 5666, 4035, 300,
        285, 10402, 1455, 1808, 1239, 819, 978, 1188, 33, 652, 1569, 1734, 1117, 986, 936, 14884,
        27, 1411, 1693, 1311, 370, 954, 10172, 200, 15134, 905, 6890, 16949, 6737, 3510, 322, 397,
        9, 60, 1049, 11030, 56, 1041, 4735, 204, 15794, 2047, 520, 234, 208, 18, 25892, 585,
        1292, 3434, 614, 2119, 10221, 1816, 656, 2658, 25509, 1545, 10462, 2977, 505, 581, 2878, 2047,
        2356, 708, 2569, 4957, 106, 2450, 1303, 326, 828, 4841, 7612, 368, 20067, 416, 588, 341,
        329, 5241, 352, 530, 93, 2897, 29, 464, 1228, 1473, 126, 92, 433, 2325, 218, 255,
    },
    {  // layer 39 (top64=69.9%)
        6819, 25, 12, 0, 1686, 7664, 3931, 1632, 16, 2445, 405, 23851, 1266, 6042, 2506, 0,
        1046, 6134, 1262, 4086, 5865, 23, 222, 1451, 2037, 2202, 1, 3398, 7, 5129, 1075, 2240,
        6702, 872, 1, 1756, 31, 1913, 394, 705, 5279, 22, 3479, 2575, 2784, 7, 5579, 0,
        2425, 1675, 1642, 0, 2144, 1649, 252, 972, 778, 4006, 1532, 0, 0, 6999, 2761, 798,
        0, 5280, 0, 2, 2744, 651, 727, 772, 21, 3186, 71, 2841, 26, 6673, 244, 2661,
        0, 6415, 1826, 7158, 2391, 455, 2189, 3426, 658, 10801, 4144, 3257, 1526, 34917, 396, 2889,
        1097, 2, 587, 198, 0, 1417, 38, 9535, 331, 2555, 380, 1654, 456, 4899, 5737, 1522,
        909, 3028, 1214, 2473, 67, 1292, 3984, 10466, 0, 6574, 0, 11, 1396, 2309, 685, 3162,
        28, 548, 2336, 441, 384, 5401, 1160, 4761, 899, 252, 14, 2861, 6696, 1, 5874, 1807,
        59, 115, 2880, 1019, 152, 134, 2, 60, 3801, 2, 4, 2621, 2937, 414, 1539, 6185,
        7163, 2264, 6346, 5282, 2, 7244, 2281, 3456, 5963, 4904, 3016, 1159, 180, 938, 475, 3481,
        1276, 56, 1502, 894, 791, 1809, 24, 1435, 2232, 1, 43, 1462, 118, 3510, 1804, 123,
        35, 2320, 4182, 2086, 51, 97, 7, 5168, 421, 2899, 396, 2078, 10761, 60, 5, 1625,
        1694, 192, 13223, 10774, 9088, 717, 2162, 3557, 3647, 8304, 8224, 2252, 5894, 3949, 2495, 0,
        0, 14, 1079, 412, 3945, 623, 9371, 1220, 10242, 430, 2364, 3087, 5387, 2257, 3872, 2363,
        32540, 4927, 10, 310, 2465, 10112, 4, 362, 8839, 1464, 13766, 731, 7855, 1134, 3155, 12621,
    },
};

struct Routing {
    std::vector<int32_t> active_exp;
    std::vector<int32_t> tok_offsets;
    std::vector<int32_t> tok_ids;
    std::vector<float>   tok_weights;
};

Routing build_routing_from_weights(
    int T, int E, int K_top, const std::vector<double>& weights, uint64_t seed
) {
    std::vector<std::vector<int32_t>> buckets(E);
    std::vector<double> cdf(E);
    double sum = 0.0;
    for (int e = 0; e < E; ++e) { sum += std::max(weights[e], 0.0); cdf[e] = sum; }
    for (double& v : cdf) v /= (sum > 0.0 ? sum : 1.0);
    uint64_t rng = seed;
    auto next_u64 = [&]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    for (int t = 0; t < T; ++t) {
        int chosen[16];
        for (int k = 0; k < K_top; ++k) {
            int e = 0;
            for (int tries = 0; tries < 64; ++tries) {
                const double u = static_cast<double>(next_u64() & 0xFFFFFFFFULL) / 4294967296.0;
                e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (e >= E) e = E - 1;
                bool dup = false;
                for (int j = 0; j < k; ++j) if (chosen[j] == e) { dup = true; break; }
                if (!dup) break;
            }
            chosen[k] = e;
            buckets[e].push_back(t);
        }
    }
    Routing r;
    r.tok_offsets.push_back(0);
    for (int e = 0; e < E; ++e) {
        if (!buckets[e].empty()) {
            r.active_exp.push_back(e);
            for (int t : buckets[e]) {
                r.tok_ids.push_back(t);
                r.tok_weights.push_back(1.0f / static_cast<float>(K_top));
            }
            r.tok_offsets.push_back(static_cast<int32_t>(r.tok_ids.size()));
        }
    }
    return r;
}

Routing build_real_layer_routing(int T, int layer_slot, bool sort_hot_first, uint64_t seed) {
    std::vector<double> w(256);
    for (int e = 0; e < 256; ++e) w[e] = static_cast<double>(kY4RealCounts[layer_slot][e]);
    if (sort_hot_first) {
        std::sort(w.begin(), w.end(), std::greater<double>());
    }
    return build_routing_from_weights(T, 256, 8, w, seed);
}

Routing build_zipf_routing(int T, bool shuffle_ids, uint64_t seed) {
    std::vector<double> w(256);
    for (int e = 0; e < 256; ++e) w[e] = 1.0 / std::pow(static_cast<double>(e) + 8.0, 0.85);
    if (shuffle_ids) {
        uint64_t rng = seed ^ 0x55AA55AA12345678ULL;
        for (int i = 255; i > 0; --i) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            int j = static_cast<int>((rng >> 33) % static_cast<uint64_t>(i + 1));
            std::swap(w[i], w[j]);
        }
    }
    return build_routing_from_weights(T, 256, 8, w, seed);
}

Routing build_uniform_routing(int T, uint64_t seed) {
    std::vector<double> w(256, 1.0);
    return build_routing_from_weights(T, 256, 8, w, seed);
}

struct TileWindowStats {
    int n_tiles = 0;
    int max_ft = 0;
    int min_ft = 0;
    double std_ft = 0.0;
    double avg_uniq_sw4 = 0.0;
};

TileWindowStats compute_tile_stats(const std::vector<MoeTcTile>& tiles, int W = 42) {
    TileWindowStats s;
    s.n_tiles = static_cast<int>(tiles.size());
    std::unordered_set<int> seen;
    std::vector<int> ft(tiles.size(), 0);
    for (size_t i = 0; i < tiles.size(); ++i) {
        if (seen.insert(tiles[i].u).second) ft[i] = 1;
    }
    std::vector<int> wins;
    for (size_t i = 0; i < tiles.size(); i += W) {
        if (tiles.size() - i < static_cast<size_t>(W / 2)) break;
        int sum = 0;
        for (size_t j = i; j < std::min(i + static_cast<size_t>(W), tiles.size()); ++j) sum += ft[j];
        wins.push_back(sum);
    }
    if (!wins.empty()) {
        s.max_ft = *std::max_element(wins.begin(), wins.end());
        s.min_ft = *std::min_element(wins.begin(), wins.end());
        double mean = std::accumulate(wins.begin(), wins.end(), 0.0) / static_cast<double>(wins.size());
        double v = 0.0;
        for (int x : wins) v += (x - mean) * (x - mean);
        s.std_ft = std::sqrt(v / static_cast<double>(wins.size()));
    }
    double sw_sum = 0.0;
    int sw_cnt = 0;
    for (size_t i = 0; i < tiles.size(); i += 4) {
        std::unordered_set<int> u4;
        for (size_t j = i; j < std::min(i + 4, tiles.size()); ++j) u4.insert(tiles[j].u);
        sw_sum += static_cast<double>(u4.size());
        ++sw_cnt;
    }
    s.avg_uniq_sw4 = sw_cnt > 0 ? sw_sum / sw_cnt : 0.0;
    return s;
}

bool verify_tile_bijection(
    const std::vector<int32_t>& h_off, int U,
    int32_t* d_off, MoeTcTile* d_tiles, int32_t* d_nt, int mode,
    TileWindowStats* out_stats = nullptr
) {
    CK(cudaMemcpy(d_off, h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    build_moe_tc_tiles_bm128_kernel<<<1, 256>>>(nullptr, d_off, d_tiles, d_nt, U);
    int32_t nt_ref = 0;
    CK(cudaMemcpy(&nt_ref, d_nt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<MoeTcTile> ref(nt_ref);
    if (nt_ref > 0) CK(cudaMemcpy(ref.data(), d_tiles, nt_ref * sizeof(MoeTcTile), cudaMemcpyDeviceToHost));

    CK(cudaMemset(d_tiles, 0xFF, std::max(nt_ref, 1) * sizeof(MoeTcTile)));
    CK(cudaMemset(d_nt, 0xFF, sizeof(int32_t)));
    launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, nullptr, mode);
    int32_t nt_got = 0;
    CK(cudaMemcpy(&nt_got, d_nt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (nt_got != nt_ref) return false;
    std::vector<MoeTcTile> got(nt_got);
    if (nt_got > 0) CK(cudaMemcpy(got.data(), d_tiles, nt_got * sizeof(MoeTcTile), cudaMemcpyDeviceToHost));
    if (out_stats) *out_stats = compute_tile_stats(got);

    auto cmp = [](const MoeTcTile& a, const MoeTcTile& b) {
        if (a.u != b.u) return a.u < b.u;
        if (a.m_start != b.m_start) return a.m_start < b.m_start;
        return a.m_count < b.m_count;
    };
    std::sort(ref.begin(), ref.end(), cmp);
    std::sort(got.begin(), got.end(), cmp);
    for (int i = 0; i < nt_ref; ++i) {
        if (ref[i].u != got[i].u || ref[i].m_start != got[i].m_start || ref[i].m_count != got[i].m_count) {
            return false;
        }
    }
    return true;
}

void test_tile_bijections() {
    std::printf("\n================================================================================\n");
    std::printf("1. Tile-Builder Bijection & First-Touch Leveling Verification\n");
    std::printf("================================================================================\n");
    const int max_U = 320;
    int32_t *d_off, *d_nt;
    MoeTcTile* d_tiles;
    CK(cudaMalloc(&d_off, (max_U + 1) * sizeof(int32_t)));
    CK(cudaMalloc(&d_tiles, 4096 * sizeof(MoeTcTile)));
    CK(cudaMalloc(&d_nt, sizeof(int32_t)));

    auto make_offs = [](const std::vector<int>& cnts) {
        std::vector<int32_t> o(cnts.size() + 1, 0);
        for (size_t i = 0; i < cnts.size(); ++i) o[i + 1] = o[i] + cnts[i];
        return o;
    };

    struct EdgeCase { const char* name; std::vector<int> cnts; };
    std::vector<EdgeCase> edges;
    edges.push_back({"U=1 single-tile", {37}});
    edges.push_back({"U=1 multi-tile", {513}});
    {
        std::vector<int> c(7); for (int i = 0; i < 7; ++i) c[i] = (i % 2 == 0) ? 300 : 40;
        edges.push_back({"U=7 mixed", c});
    }
    {
        std::vector<int> c(63); for (int i = 0; i < 63; ++i) c[i] = (i < 5) ? 500 : 12;
        edges.push_back({"U=63 skew", c});
    }
    {
        std::vector<int> c(193); for (int i = 0; i < 193; ++i) c[i] = (i % 3 == 0) ? 260 : 50;
        edges.push_back({"U=193 odd", c});
    }
    {
        std::vector<int> c(255, 64);
        edges.push_back({"U=255 all-single", c});
    }
    {
        std::vector<int> c(256, 300);
        edges.push_back({"U=256 all-multi", c});
    }
    {
        std::vector<int> c(256, 50); c[0] = 900;
        edges.push_back({"U=256 1-multi+255-single", c});
    }
    {
        std::vector<int> c(256, 300); c[255] = 17;
        edges.push_back({"U=256 255-multi+1-single", c});
    }
    {
        std::vector<int> c(300, 140);
        edges.push_back({"U=300 fallback", c});
    }

    bool all_ok = true;
    for (const auto& ec : edges) {
        const auto offs = make_offs(ec.cnts);
        for (int m = 1; m <= 3; ++m) {
            if (!verify_tile_bijection(offs, static_cast<int>(ec.cnts.size()), d_off, d_tiles, d_nt, m)) {
                std::fprintf(stderr, "  [FAIL] Bijection failed on %s mode=%d\n", ec.name, m);
                all_ok = false;
            }
        }
    }
    check_gate(all_ok, "Tile bijection exact across all 10 edge cases x modes 1/2/3");

    // Inspect window leveling stats on real Layer 2 routing (base ID order vs hot-first ID order)
    for (int hf = 0; hf <= 1; ++hf) {
        const auto r = build_real_layer_routing(8192, 1, hf != 0, 1001ULL + hf);
        const int U = static_cast<int>(r.active_exp.size());
        std::printf("  Window stats [Real L2 T=8192 %s, U=%d]:\n", hf ? "Hot-First" : "Base-ID", U);
        for (int m = 0; m <= 3; ++m) {
            TileWindowStats st{};
            bool ok = verify_tile_bijection(r.tok_offsets, U, d_off, d_tiles, d_nt, m, &st);
            if (!ok) all_ok = false;
            std::printf("    mode=%d | tiles=%3d | first-touch/42-tile win: min=%2d max=%2d std=%5.2f | uniq/4tile=%5.3f\n",
                        m, st.n_tiles, st.min_ft, st.max_ft, st.std_ft, st.avg_uniq_sw4);
        }
    }
    check_gate(all_ok, "Tile bijection exact on real L2 routing (base & hot-first)");

    cudaFree(d_off); cudaFree(d_tiles); cudaFree(d_nt);
}

void test_parity_graph_and_bench(L2Flusher& flusher) {
    std::printf("\n================================================================================\n");
    std::printf("2. Kernel Attributes, Bit-Exact Parity, 10x Graph, & Interleaved Cold-L2 A/B\n");
    std::printf("================================================================================\n");
    std::printf("  Defaults: OPTC_MOE_TILE_LEVEL_Y4=%d | OPTC_MOE_GU_PREFILL_3S_Y4=%d\n",
                optc_moe_tile_level_y4(), optc_moe_gu_prefill_3s_y4() ? 1 : 0);

    check_kernel_attrs("Base Tile Builder (ascending)", build_moe_tc_tiles_bm128_kernel, 256);
    check_kernel_attrs("Y4c Tile Builder (leveling)",   build_moe_tc_tiles_bm128_level_y4_kernel, 256);
    check_kernel_attrs("Y2 GU: 2-stage 54KB (wait<0>)", moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2_kernel, 256, 55296);
    check_kernel_attrs("Y4c GU: 3-stage 81KB (wait<1>)", moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y4_3s_kernel, 256, 82944);
    check_kernel_attrs("M3 Down: 8w BM128 BN128",       moe_nvfp4_tc_down_bm128_1t_m3_kernel, 256);

    const int E = 256, K_top = 8, H = 2048, I = 512, max_T = 8192, max_M = max_T * K_top;
    uint32_t *d_xq4, *d_mq4_ref, *d_mq4_cand;
    uint8_t  *d_xs1, *d_ms1_ref, *d_ms1_cand;
    uint64_t *d_wg_q4, *d_wu_q4, *d_wd_q4;
    uint8_t  *d_wg_s1, *d_wu_s1, *d_wd_s1;
    float    *d_wg_s2, *d_wu_s2, *d_wd_s2, *d_tw;
    __nv_bfloat16 *d_y_ref, *d_y_cand;
    int32_t  *d_ae, *d_off, *d_tid, *d_nt;
    MoeTcTile* d_tiles;

    CK(cudaMalloc(&d_xq4,      static_cast<size_t>(max_T) * (H / 8) * sizeof(uint32_t)));
    CK(cudaMalloc(&d_xs1,      static_cast<size_t>(max_T) * (H / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_mq4_ref,  static_cast<size_t>(max_M) * (I / 8) * sizeof(uint32_t)));
    CK(cudaMalloc(&d_ms1_ref,  static_cast<size_t>(max_M) * (I / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_mq4_cand, static_cast<size_t>(max_M) * (I / 8) * sizeof(uint32_t)));
    CK(cudaMalloc(&d_ms1_cand, static_cast<size_t>(max_M) * (I / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_wg_q4,    static_cast<size_t>(E) * I * (H / 16) * sizeof(uint64_t)));
    CK(cudaMalloc(&d_wu_q4,    static_cast<size_t>(E) * I * (H / 16) * sizeof(uint64_t)));
    CK(cudaMalloc(&d_wd_q4,    static_cast<size_t>(E) * H * (I / 16) * sizeof(uint64_t)));
    CK(cudaMalloc(&d_wg_s1,    static_cast<size_t>(E) * I * (H / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_wu_s1,    static_cast<size_t>(E) * I * (H / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_wd_s1,    static_cast<size_t>(E) * H * (I / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_wg_s2,    E * sizeof(float)));
    CK(cudaMalloc(&d_wu_s2,    E * sizeof(float)));
    CK(cudaMalloc(&d_wd_s2,    E * sizeof(float)));
    CK(cudaMalloc(&d_y_ref,    static_cast<size_t>(max_T) * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_y_cand,   static_cast<size_t>(max_T) * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_ae,       E * sizeof(int32_t)));
    CK(cudaMalloc(&d_off,      (E + 1) * sizeof(int32_t)));
    CK(cudaMalloc(&d_tid,      max_M * sizeof(int32_t)));
    CK(cudaMalloc(&d_tw,       max_M * sizeof(float)));
    CK(cudaMalloc(&d_tiles,    (E + max_M / 64 + 256) * sizeof(MoeTcTile)));
    CK(cudaMalloc(&d_nt,       sizeof(int32_t)));

    fill_mxf4_rand_kernel<<<512, 256>>>(d_xq4, d_xs1, static_cast<size_t>(max_T) * (H / 16), 401ULL);
    fill_mxf4_rand_kernel<<<1024, 256>>>(reinterpret_cast<uint32_t*>(d_wg_q4), d_wg_s1, static_cast<size_t>(E) * I * (H / 16), 402ULL);
    fill_mxf4_rand_kernel<<<1024, 256>>>(reinterpret_cast<uint32_t*>(d_wu_q4), d_wu_s1, static_cast<size_t>(E) * I * (H / 16), 403ULL);
    fill_mxf4_rand_kernel<<<1024, 256>>>(reinterpret_cast<uint32_t*>(d_wd_q4), d_wd_s1, static_cast<size_t>(E) * H * (I / 16), 404ULL);
    fill_f32_rand_kernel<<<32, 256>>>(d_wg_s2, E, 405ULL, 0.5f, 1.5f);
    fill_f32_rand_kernel<<<32, 256>>>(d_wu_s2, E, 406ULL, 0.5f, 1.5f);
    fill_f32_rand_kernel<<<32, 256>>>(d_wd_s2, E, 407ULL, 0.5f, 1.5f);
    CK(cudaDeviceSynchronize());

    // 2a) Bit-exact GU parity (modes 1/2/3 + 3-stage GU + edge H values)
    {
        const auto r = build_real_layer_routing(2048, 1, false, 501ULL);
        const int U = static_cast<int>(r.active_exp.size());
        const int M_tot = static_cast<int>(r.tok_ids.size());
        const int max_tiles = U + (M_tot + 127) / 128;
        CK(cudaMemcpy(d_ae,  r.active_exp.data(), U * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_off, r.tok_offsets.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tid, r.tok_ids.data(), M_tot * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tw,  r.tok_weights.data(), M_tot * sizeof(float), cudaMemcpyHostToDevice));

        const size_t q4_bytes = static_cast<size_t>(M_tot) * (I / 2);
        const size_t s1_bytes = static_cast<size_t>(M_tot) * (I / 16);
        std::vector<uint8_t> hq_ref(q4_bytes), hq_c(q4_bytes), hs_ref(s1_bytes), hs_c(s1_bytes);

        // Baseline: mode=0 + Y2
        CK(cudaMemset(d_mq4_ref, 0xAA, q4_bytes)); CK(cudaMemset(d_ms1_ref, 0xAA, s1_bytes));
        launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, nullptr, 0);
        launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
            d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
            d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_ref, d_ms1_ref, max_tiles, H, I, nullptr, true);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hq_ref.data(), d_mq4_ref, q4_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs_ref.data(), d_ms1_ref, s1_bytes, cudaMemcpyDeviceToHost));

        for (int m = 1; m <= 3; ++m) {
            CK(cudaMemset(d_mq4_cand, 0x55, q4_bytes)); CK(cudaMemset(d_ms1_cand, 0x55, s1_bytes));
            launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, nullptr, m);
            launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
                d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_cand, d_ms1_cand, max_tiles, H, I, nullptr, true);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hq_c.data(), d_mq4_cand, q4_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs_c.data(), d_ms1_cand, s1_bytes, cudaMemcpyDeviceToHost));
            size_t dq = count_diff_bytes(hq_ref, hq_c), ds = count_diff_bytes(hs_ref, hs_c);
            char msg[160];
            std::snprintf(msg, sizeof(msg), "GU Parity [Y2 + tile_level=%d]: q4_diff=%zu s1_diff=%zu", m, dq, ds);
            check_gate(dq == 0 && ds == 0, msg);
        }

        // 3-stage GU parity on H in {128, 256, 384, 512, 2048} (covers n_k128 mod 3 in {0, 1, 2}!)
        const int h_cases[] = {128, 256, 384, 512, 2048};
        bool all_3s_ok = true;
        for (int hc : h_cases) {
            CK(cudaMemset(d_mq4_ref,  0xAA, q4_bytes)); CK(cudaMemset(d_ms1_ref,  0xAA, s1_bytes));
            CK(cudaMemset(d_mq4_cand, 0x55, q4_bytes)); CK(cudaMemset(d_ms1_cand, 0x55, s1_bytes));
            launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, nullptr, 0);
            launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
                d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_ref, d_ms1_ref, max_tiles, hc, I, nullptr, true);
            launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, nullptr, 3);
            launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y4_3s(
                d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_cand, d_ms1_cand, max_tiles, hc, I, nullptr, true);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hq_ref.data(), d_mq4_ref,  q4_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs_ref.data(), d_ms1_ref,  s1_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hq_c.data(),   d_mq4_cand, q4_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs_c.data(),   d_ms1_cand, s1_bytes, cudaMemcpyDeviceToHost));
            if (count_diff_bytes(hq_ref, hq_c) != 0 || count_diff_bytes(hs_ref, hs_c) != 0) {
                std::fprintf(stderr, "  [FAIL] Y4 3-stage parity mismatch at H=%d!\n", hc);
                all_3s_ok = false;
            }
        }
        check_gate(all_3s_ok, "GU Parity [Y4 3-stage + tile_level=3 vs Y2] bit-exact across H={128,256,384,512,2048}");

        // Full GU+Down cosine check (mode=3 + 3-stage vs mode=0 + Y2)
        const size_t y_elems = static_cast<size_t>(2048) * H;
        CK(cudaMemset(d_y_ref,  0, y_elems * sizeof(__nv_bfloat16)));
        CK(cudaMemset(d_y_cand, 0, y_elems * sizeof(__nv_bfloat16)));
        launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, nullptr, 0);
        launch_moe_nvfp4_tc_down_bm128_1t_m3(
            d_mq4_ref, d_ms1_ref, d_wd_q4, d_wd_s1, d_wd_s2,
            d_ae, d_off, d_tid, d_tw, d_tiles, d_nt, d_y_ref, max_tiles, H, I, nullptr, true);
        launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, nullptr, 3);
        launch_moe_nvfp4_tc_down_bm128_1t_m3(
            d_mq4_cand, d_ms1_cand, d_wd_q4, d_wd_s1, d_wd_s2,
            d_ae, d_off, d_tid, d_tw, d_tiles, d_nt, d_y_cand, max_tiles, H, I, nullptr, true);
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> hy_ref(y_elems), hy_c(y_elems);
        CK(cudaMemcpy(hy_ref.data(), d_y_ref,  y_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy_c.data(),   d_y_cand, y_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        size_t y_db = 0;
        double cos_y = cosine_bf16(hy_ref, hy_c, y_db);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "Full GU+Down Parity [m3+3s vs m0+Y2]: cos=%.7f (atomic bf16 diffs=%zu/%zu)",
                      cos_y, y_db, y_elems);
        check_gate(cos_y >= 0.999999, msg);

        // 2b) 10x CUDA Graph capture & replay determinism (both m3+Y2 and m3+Y4_3s)
        for (int use_3s = 0; use_3s <= 1; ++use_3s) {
            cudaStream_t st;
            CK(cudaStreamCreate(&st));
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, st, 3);
            if (use_3s) {
                launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y4_3s(
                    d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                    d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_cand, d_ms1_cand, max_tiles, H, I, st, true);
            } else {
                launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
                    d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                    d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_cand, d_ms1_cand, max_tiles, H, I, st, true);
            }
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<uint8_t> fq(q4_bytes), fs(s1_bytes);
            size_t g_diffs = 0;
            for (int rep = 0; rep < 10; ++rep) {
                CK(cudaMemsetAsync(d_mq4_cand, 0, q4_bytes, st));
                CK(cudaMemsetAsync(d_ms1_cand, 0, s1_bytes, st));
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(hq_c.data(), d_mq4_cand, q4_bytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hs_c.data(), d_ms1_cand, s1_bytes, cudaMemcpyDeviceToHost));
                if (rep == 0) { fq = hq_c; fs = hs_c; }
                else { g_diffs += count_diff_bytes(fq, hq_c) + count_diff_bytes(fs, hs_c); }
            }
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            CK(cudaStreamDestroy(st));
            std::snprintf(msg, sizeof(msg), "10x CUDA Graph determinism [tile_level=3 + %s]: diff_bits=%zu",
                          use_3s ? "Y4_3s" : "Y2", g_diffs);
            check_gate(g_diffs == 0, msg);
        }
    }

    // 2c) Tile builder micro-timing (m0 vs m1 vs m2 vs m3)
    {
        const auto r = build_real_layer_routing(8192, 1, false, 601ULL);
        const int U = static_cast<int>(r.active_exp.size());
        CK(cudaMemcpy(d_off, r.tok_offsets.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        std::printf("\n  Tile-builder micro-cost (T=8192 Real L2, U=%d, 200 back-to-back launches):\n", U);
        for (int m = 0; m <= 3; ++m) {
            for (int w = 0; w < 20; ++w) launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, nullptr, m);
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(ev0));
            for (int it = 0; it < 200; ++it) launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, nullptr, m);
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
            std::printf("    mode=%d: %.3f us/call\n", m, ms * 1000.0f / 200.0f);
        }
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    }

    // 2d) Interleaved Cold-L2 Paired Benchmarks (round-robin per iteration!)
    struct BenchCase {
        const char* name;
        int T;
        Routing r;
    };
    std::vector<BenchCase> bcases;
    bcases.push_back({"T=8192 Real-L0  BaseID",  8192, build_real_layer_routing(8192, 0, false, 701ULL)});
    bcases.push_back({"T=8192 Real-L2  BaseID",  8192, build_real_layer_routing(8192, 1, false, 702ULL)});
    bcases.push_back({"T=8192 Real-L21 BaseID",  8192, build_real_layer_routing(8192, 2, false, 703ULL)});
    bcases.push_back({"T=8192 Real-L39 BaseID",  8192, build_real_layer_routing(8192, 3, false, 704ULL)});
    bcases.push_back({"T=8192 Real-L2  Hot1st",  8192, build_real_layer_routing(8192, 1, true,  705ULL)});
    bcases.push_back({"T=8192 Real-L21 Hot1st",  8192, build_real_layer_routing(8192, 2, true,  706ULL)});
    bcases.push_back({"T=8192 Zipf     RandID",  8192, build_zipf_routing(8192, true,  707ULL)});
    bcases.push_back({"T=8192 Uniform",          8192, build_uniform_routing(8192,     708ULL)});
    bcases.push_back({"T=4096 Real-L2  BaseID",  4096, build_real_layer_routing(4096, 1, false, 709ULL)});
    bcases.push_back({"T=4096 Real-L2  Hot1st",  4096, build_real_layer_routing(4096, 1, true,  710ULL)});

    constexpr int kNV = 6;
    const char* vnames[kNV] = {"m0+Y2", "m1+Y2", "m2+Y2", "m3+Y2", "m0+3s", "m3+3s"};
    const int   vmode[kNV]  = {0, 1, 2, 3, 0, 3};
    const bool  v3s[kNV]    = {false, false, false, false, true, true};

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    for (int include_down = 0; include_down <= 1; ++include_down) {
        std::printf("\n  Interleaved Cold-L2 %s (12 iters, median us; delta vs m0+Y2):\n",
                    include_down ? "TileBuild + GU + Down_M3" : "TileBuild + GU only");
        std::printf("  %-23s | %8s | %13s | %13s | %13s | %13s | %13s\n",
                    "Distribution", vnames[0], vnames[1], vnames[2], vnames[3], vnames[4], vnames[5]);
        std::printf("  ------------------------+----------+---------------+---------------+---------------+---------------+---------------\n");

        for (const auto& bc : bcases) {
            const int U = static_cast<int>(bc.r.active_exp.size());
            const int M_tot = static_cast<int>(bc.r.tok_ids.size());
            const int max_tiles = U + (M_tot + 127) / 128;
            CK(cudaMemcpy(d_ae,  bc.r.active_exp.data(),  U * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_off, bc.r.tok_offsets.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tid, bc.r.tok_ids.data(),     M_tot * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tw,  bc.r.tok_weights.data(), M_tot * sizeof(float), cudaMemcpyHostToDevice));

            auto run_one = [&](int vi) {
                launch_build_moe_tc_tiles_bm128(nullptr, d_off, d_tiles, d_nt, U, nullptr, vmode[vi]);
                if (v3s[vi]) {
                    launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y4_3s(
                        d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                        d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_cand, d_ms1_cand, max_tiles, H, I, nullptr, true);
                } else {
                    launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
                        d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                        d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_cand, d_ms1_cand, max_tiles, H, I, nullptr, true);
                }
                if (include_down) {
                    launch_moe_nvfp4_tc_down_bm128_1t_m3(
                        d_mq4_cand, d_ms1_cand, d_wd_q4, d_wd_s1, d_wd_s2,
                        d_ae, d_off, d_tid, d_tw, d_tiles, d_nt, d_y_cand, max_tiles, H, I, nullptr, true);
                }
            };

            // Warmup
            for (int w = 0; w < 3; ++w) {
                for (int vi = 0; vi < kNV; ++vi) { flusher.flush(); run_one(vi); }
            }
            CK(cudaDeviceSynchronize());

            constexpr int kIters = 12;
            std::vector<float> times[kNV];
            for (int vi = 0; vi < kNV; ++vi) times[vi].resize(kIters);
            for (int it = 0; it < kIters; ++it) {
                // Reverse order on odd iterations (ABBA) to cancel any thermal ramp
                for (int step = 0; step < kNV; ++step) {
                    const int vi = (it & 1) ? (kNV - 1 - step) : step;
                    flusher.flush();
                    CK(cudaEventRecord(ev0));
                    run_one(vi);
                    CK(cudaEventRecord(ev1));
                    CK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CK(cudaEventElapsedTime(&ms, ev0, ev1));
                    times[vi][it] = ms * 1000.0f;
                }
            }
            float med[kNV];
            for (int vi = 0; vi < kNV; ++vi) {
                std::sort(times[vi].begin(), times[vi].end());
                med[vi] = times[vi][kIters / 2];
            }
            std::printf("  %-23s | %6.1fus", bc.name, med[0]);
            for (int vi = 1; vi < kNV; ++vi) {
                const double pct = 100.0 * (med[vi] - med[0]) / med[0];
                std::printf(" | %5.1f(%+5.1f%%)", med[vi], pct);
            }
            std::printf("\n");
        }
    }

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    cudaFree(d_xq4); cudaFree(d_xs1); cudaFree(d_mq4_ref); cudaFree(d_ms1_ref);
    cudaFree(d_mq4_cand); cudaFree(d_ms1_cand);
    cudaFree(d_wg_q4); cudaFree(d_wu_q4); cudaFree(d_wd_q4);
    cudaFree(d_wg_s1); cudaFree(d_wu_s1); cudaFree(d_wd_s1);
    cudaFree(d_wg_s2); cudaFree(d_wu_s2); cudaFree(d_wd_s2);
    cudaFree(d_y_ref); cudaFree(d_y_cand);
    cudaFree(d_ae); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_tw);
    cudaFree(d_tiles); cudaFree(d_nt);
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave Y4c MoE Prefill Tile-Leveling & 3-Stage GU Suite | GPU: %s (SM %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    L2Flusher flusher;
    flusher.init();

    test_tile_bijections();
    test_parity_graph_and_bench(flusher);

    flusher.destroy();
    std::printf("\n================================================================================\n");
    std::printf("SUMMARY: %d failures\n", g_failures);
    std::printf("================================================================================\n");
    return g_failures == 0 ? 0 : 1;
}
