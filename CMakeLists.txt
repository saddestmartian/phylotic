cmake_minimum_required(VERSION 3.24)
project(phylotic LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default: NVIDIA Blackwell RTX 50-series (sm_120a)
set(CUDA_ARCH "120a" CACHE STRING "CUDA SM architecture (default: 120a for RTX 5090 Blackwell)")
set(CMAKE_CUDA_ARCHITECTURES "${CUDA_ARCH}")

find_package(CUDAToolkit REQUIRED)

add_executable(phylotic-server
    src/phylotic_server.cu
)

target_include_directories(phylotic-server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
)

target_compile_options(phylotic-server PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/EHsc,/utf-8,/bigobj>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2 /EHsc /utf-8 /bigobj>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>
)

target_link_libraries(phylotic-server PRIVATE
    CUDA::cudart
    CUDA::cublas
    $<$<PLATFORM_ID:Windows>:ws2_32>
    $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
)

option(PHYLOTIC_BUILD_TESTS "Enable CTest smoke & CUDA kernel test targets" OFF)
if(PHYLOTIC_BUILD_TESTS)
    enable_testing()
    add_test(NAME phylotic_smoke COMMAND phylotic-server --smoke-self-test)
endif()
