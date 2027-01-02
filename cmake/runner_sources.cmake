# Multi-TU Runner Source Lists (`cmake/runner_sources.cmake`)
#
# Each monolithic runner is split into:
#   - A thin pure-C++20 host orchestration TU (`*_runner.cpp`, compiled by host CXX / `cl.exe`
#     with ZERO `kernels/*.cuh` includes -> ~4-6s incremental rebuild for host/SAM/graph/boot edits!)
#   - Dedicated sm_120a `-rdc=false` CUDA kernel TU(s) (`*.cu`) with disjoint kernel headers
#     (zero LNK2005 duplicate symbols, 0 B spills/stack/lmem, 0 [R+UR] SASS).
#
# Included optionally by `CMakeLists.txt` via:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/runner_sources.cmake OPTIONAL)

set(PHYLOTIC_QWEN4_SOURCES
    src/runners/qwen4_runner.cpp
    src/runners/qwen4_backend.cu
    src/runners/qwen4_batch_kernels.cu
    src/runners/qwen4_moe_tma_kernels.cu
    src/runners/qwen4_moe_mixed_tm_kernels.cu
    src/runners/qwen4_hc_a4_kernels.cu
    src/runners/qwen4_gdn_a5_kernels.cu
    src/runners/qwen4_lastkv_kernels.cu
)

set(PHYLOTIC_MUSE_SOURCES
    src/runners/dense_hybrid_runner.cpp
    src/runners/dense_hybrid_attn_kernels.cu
    src/runners/dense_hybrid_gemm_kernels.cu
    src/runners/dense_hybrid_batch_kernels.cu
)

set(PHYLOTIC_NANO_SOURCES
    src/runners/nemochonk_runner.cpp
    src/runners/nemochonk_ops_kernels.cu
    src/runners/nemochonk_gemm_kernels.cu
    src/runners/nemochonk_batch_kernels.cu
)

set(PHYLOTIC_FLASH_NEXT_SOURCES
    src/runners/flash_next_runner.cpp
    src/runners/flash_next_ops_kernels.cu
    src/runners/flash_next_gemm_kernels.cu
    src/runners/flash_next_batch_kernels.cu
    src/runners/flash_next_gdn_a5_kernels.cu
    src/runners/flash_next_tiered_moe.cu
)
