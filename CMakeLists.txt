cmake_minimum_required(VERSION 3.24)
project(phylotic LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Default: NVIDIA Blackwell RTX 50-series (sm_120a)
set(CUDA_ARCH "120a" CACHE STRING "CUDA SM architecture (default: 120a for RTX 5090 Blackwell)")
set(CMAKE_CUDA_ARCHITECTURES "${CUDA_ARCH}")

# =============================================================================
# Developer Inner-Loop Controls: sccache, Scoped Runner Build, Test Scope, Gate
# =============================================================================
set(PHYLOTIC_USE_SCCACHE "AUTO" CACHE STRING
    "Use sccache compiler launcher for C++/CUDA (AUTO, ON, OFF). Set SCCACHE_DIR to share cache across worktrees.")
set_property(CACHE PHYLOTIC_USE_SCCACHE PROPERTY STRINGS AUTO ON OFF)

set(PHYLOTIC_BUILD_ONLY "all" CACHE STRING
    "Restrict runner(s) compiled into phylotic-server (all, qwen4, muse, nano, flash_next, inkling2, afmoe, minimax_m2)")
set_property(CACHE PHYLOTIC_BUILD_ONLY PROPERTY STRINGS all qwen4 muse nano flash_next inkling2 afmoe minimax_m2)

set(PHYLOTIC_TEST_SCOPE "all" CACHE STRING
    "Restrict CTest targets built/registered (all, core, qwen4, muse, nano, flash_next, inkling2, afmoe, minimax_m2, or semicolon list)")
set_property(CACHE PHYLOTIC_TEST_SCOPE PROPERTY STRINGS all core qwen4 muse nano flash_next inkling2 afmoe minimax_m2)

option(PHYLOTIC_BUILD_TESTS "Enable CTest L0/L1/L2 CPU, CUDA kernel, and smoke test targets" OFF)
option(PHYLOTIC_PTXAS_GATE "Capture single-pass nvcc -Xptxas=-v report and register PTXAS/SMEM/SASS CTests" OFF)
set(PHYLOTIC_PTXAS_LOG "${CMAKE_BINARY_DIR}/ptxas_report.log" CACHE FILEPATH
    "Path to Qwen4 nvcc -Xptxas=-v log checked by ptxas_spill_smem_gate")

# Validate PHYLOTIC_BUILD_ONLY
string(TOLOWER "${PHYLOTIC_BUILD_ONLY}" _phylotic_build_only_norm)
set(_valid_build_only "all" "qwen4" "muse" "nano" "flash_next" "inkling2" "afmoe" "minimax_m2")
if(NOT _phylotic_build_only_norm IN_LIST _valid_build_only)
    message(FATAL_ERROR
        "Invalid PHYLOTIC_BUILD_ONLY='${PHYLOTIC_BUILD_ONLY}'. Expected one of: all, qwen4, muse, nano, flash_next, inkling2, afmoe, minimax_m2")
endif()

set(PHYLOTIC_ENABLE_QWEN4 0)
set(PHYLOTIC_ENABLE_MUSE 0)
set(PHYLOTIC_ENABLE_NANO 0)
set(PHYLOTIC_ENABLE_FLASH_NEXT 0)
set(PHYLOTIC_ENABLE_INKLING2 0)
set(PHYLOTIC_ENABLE_AFMOE 0)
set(PHYLOTIC_ENABLE_MINIMAX_M2 0)
if(_phylotic_build_only_norm STREQUAL "all" OR _phylotic_build_only_norm STREQUAL "qwen4")
    set(PHYLOTIC_ENABLE_QWEN4 1)
endif()
if(_phylotic_build_only_norm STREQUAL "all" OR _phylotic_build_only_norm STREQUAL "muse")
    set(PHYLOTIC_ENABLE_MUSE 1)
endif()
if(_phylotic_build_only_norm STREQUAL "all" OR _phylotic_build_only_norm STREQUAL "nano")
    set(PHYLOTIC_ENABLE_NANO 1)
endif()
if(_phylotic_build_only_norm STREQUAL "all" OR _phylotic_build_only_norm STREQUAL "flash_next")
    set(PHYLOTIC_ENABLE_FLASH_NEXT 1)
endif()
if(_phylotic_build_only_norm STREQUAL "all" OR _phylotic_build_only_norm STREQUAL "inkling2")
    set(PHYLOTIC_ENABLE_INKLING2 1)
endif()
if(_phylotic_build_only_norm STREQUAL "all" OR _phylotic_build_only_norm STREQUAL "afmoe")
    set(PHYLOTIC_ENABLE_AFMOE 1)
endif()
if(_phylotic_build_only_norm STREQUAL "all" OR _phylotic_build_only_norm STREQUAL "minimax_m2")
    set(PHYLOTIC_ENABLE_MINIMAX_M2 1)
endif()

# Validate PHYLOTIC_TEST_SCOPE (supports single value or semicolon-separated list)
set(_phylotic_test_scopes "")
set(_valid_test_scopes "all" "core" "qwen4" "muse" "nano" "flash_next" "inkling2" "afmoe" "minimax_m2")
foreach(_raw_scope IN LISTS PHYLOTIC_TEST_SCOPE)
    string(TOLOWER "${_raw_scope}" _sc)
    if(NOT _sc IN_LIST _valid_test_scopes)
        message(FATAL_ERROR
            "Invalid PHYLOTIC_TEST_SCOPE entry '${_raw_scope}'. Expected one of: all, core, qwen4, muse, nano, flash_next, inkling2, afmoe, minimax_m2")
    endif()
    list(APPEND _phylotic_test_scopes "${_sc}")
endforeach()
if(NOT _phylotic_test_scopes)
    set(_phylotic_test_scopes "all")
endif()

function(phylotic_scope_enabled scope_name out_var)
    if("all" IN_LIST _phylotic_test_scopes OR "${scope_name}" IN_LIST _phylotic_test_scopes)
        set(${out_var} TRUE PARENT_SCOPE)
    else()
        set(${out_var} FALSE PARENT_SCOPE)
    endif()
endfunction()

# Optional shared sccache compiler launcher (works across git worktrees via SCCACHE_DIR)
string(TOUPPER "${PHYLOTIC_USE_SCCACHE}" _sccache_mode)
set(_phylotic_sccache_active FALSE)
if(NOT _sccache_mode STREQUAL "OFF" AND NOT _sccache_mode STREQUAL "FALSE" AND NOT _sccache_mode STREQUAL "0")
    find_program(PHYLOTIC_SCCACHE_EXECUTABLE NAMES sccache
        HINTS
            "$ENV{LOCALAPPDATA}/Microsoft/WinGet/Links"
            "$ENV{USERPROFILE}/.cargo/bin"
            "$ENV{USERPROFILE}/scoop/shims"
    )
    if(PHYLOTIC_SCCACHE_EXECUTABLE)
        set(_phylotic_sccache_active TRUE)
        if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
            set(CMAKE_CXX_COMPILER_LAUNCHER "${PHYLOTIC_SCCACHE_EXECUTABLE}")
        endif()
        if(NOT CMAKE_CUDA_COMPILER_LAUNCHER)
            set(CMAKE_CUDA_COMPILER_LAUNCHER "${PHYLOTIC_SCCACHE_EXECUTABLE}")
        endif()
        if(MSVC AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.25" AND NOT DEFINED CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
            # Embedded (/Z7) keeps Debug/RelWithDebInfo MSVC compiles cacheable by sccache
            set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
        endif()
        if(DEFINED ENV{SCCACHE_DIR} AND NOT "$ENV{SCCACHE_DIR}" STREQUAL "")
            message(STATUS "Phylotic: sccache enabled (${PHYLOTIC_SCCACHE_EXECUTABLE}, shared SCCACHE_DIR active)")
        else()
            message(STATUS "Phylotic: sccache enabled (${PHYLOTIC_SCCACHE_EXECUTABLE})")
        endif()
    elseif(_sccache_mode STREQUAL "ON" OR _sccache_mode STREQUAL "TRUE" OR _sccache_mode STREQUAL "1")
        message(FATAL_ERROR
            "PHYLOTIC_USE_SCCACHE=ON but 'sccache' was not found on PATH. "
            "Install via 'winget install Mozilla.sccache' (Windows) or 'cargo install sccache', "
            "or reconfigure with -DPHYLOTIC_USE_SCCACHE=OFF.")
    else()
        message(STATUS "Phylotic: sccache not found (auto-disabled; install Mozilla.sccache and set SCCACHE_DIR to share cache across worktrees)")
    endif()
else()
    message(STATUS "Phylotic: sccache explicitly disabled (PHYLOTIC_USE_SCCACHE=${PHYLOTIC_USE_SCCACHE})")
endif()

find_package(CUDAToolkit REQUIRED)
if(PHYLOTIC_BUILD_TESTS OR PHYLOTIC_PTXAS_GATE)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
endif()

# Default single-file runner source lists; overridden when cmake/runner_sources.cmake exists (TU split).
set(PHYLOTIC_QWEN4_SOURCES src/runners/qwen4_runner.cu)
set(PHYLOTIC_MUSE_SOURCES src/runners/dense_hybrid_runner.cu)
set(PHYLOTIC_NANO_SOURCES src/runners/nemochonk_runner.cu)
set(PHYLOTIC_FLASH_NEXT_SOURCES src/runners/flash_next_runner.cu)
set(PHYLOTIC_INKLING2_SOURCES src/runners/inkling2_runner.cu)
set(PHYLOTIC_AFMOE_SOURCES src/runners/afmoe_runner.cu)
set(PHYLOTIC_MINIMAX_M2_SOURCES
    src/runners/minimax_m2_runner.cu
    src/runners/exl3_mcg_ops.cu
)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/runner_sources.cmake OPTIONAL)

set(_phylotic_server_runner_sources "")
if(PHYLOTIC_ENABLE_QWEN4)
    list(APPEND _phylotic_server_runner_sources ${PHYLOTIC_QWEN4_SOURCES})
endif()
if(PHYLOTIC_ENABLE_MUSE)
    list(APPEND _phylotic_server_runner_sources ${PHYLOTIC_MUSE_SOURCES})
endif()
if(PHYLOTIC_ENABLE_NANO)
    list(APPEND _phylotic_server_runner_sources ${PHYLOTIC_NANO_SOURCES})
endif()
if(PHYLOTIC_ENABLE_FLASH_NEXT)
    list(APPEND _phylotic_server_runner_sources ${PHYLOTIC_FLASH_NEXT_SOURCES})
endif()
if(PHYLOTIC_ENABLE_INKLING2)
    list(APPEND _phylotic_server_runner_sources ${PHYLOTIC_INKLING2_SOURCES})
endif()
if(PHYLOTIC_ENABLE_AFMOE)
    list(APPEND _phylotic_server_runner_sources ${PHYLOTIC_AFMOE_SOURCES})
endif()
if(PHYLOTIC_ENABLE_MINIMAX_M2)
    list(APPEND _phylotic_server_runner_sources ${PHYLOTIC_MINIMAX_M2_SOURCES})
endif()

set(PHYLOTIC_VISION_SOURCES src/vision/vision_encoder.cu)

if(MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X86_64")
    set_source_files_properties(src/runners/exl3_mcg_ops.cu PROPERTIES
        COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/arch:AVX2>"
    )
endif()

add_library(phylotic-runners OBJECT
    src/runners/runner_factory.cpp
    src/runners/template_runner_ref.cpp
    src/runners/hydra_drafter_kernels.cu
    ${PHYLOTIC_VISION_SOURCES}
    ${_phylotic_server_runner_sources}
)

set_target_properties(phylotic-runners PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

target_compile_definitions(phylotic-runners PRIVATE
    PHYLOTIC_ENABLE_QWEN4=${PHYLOTIC_ENABLE_QWEN4}
    PHYLOTIC_ENABLE_MUSE=${PHYLOTIC_ENABLE_MUSE}
    PHYLOTIC_ENABLE_NANO=${PHYLOTIC_ENABLE_NANO}
    PHYLOTIC_ENABLE_FLASH_NEXT=${PHYLOTIC_ENABLE_FLASH_NEXT}
    PHYLOTIC_ENABLE_INKLING2=${PHYLOTIC_ENABLE_INKLING2}
    PHYLOTIC_ENABLE_AFMOE=${PHYLOTIC_ENABLE_AFMOE}
    PHYLOTIC_ENABLE_MINIMAX_M2=${PHYLOTIC_ENABLE_MINIMAX_M2}
)

target_include_directories(phylotic-runners PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_options(phylotic-runners PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=$<IF:$<CONFIG:Debug>,/MTd,/MT>,/EHsc,/utf-8,/bigobj>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:$<IF:$<CONFIG:Debug>,/Od,/O2> /EHsc /utf-8 /bigobj>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>
)

add_executable(phylotic-server
    src/phylotic_server.cpp
    $<TARGET_OBJECTS:phylotic-runners>
)

set_target_properties(phylotic-server PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

target_compile_definitions(phylotic-server PRIVATE
    PHYLOTIC_ENABLE_QWEN4=${PHYLOTIC_ENABLE_QWEN4}
    PHYLOTIC_ENABLE_MUSE=${PHYLOTIC_ENABLE_MUSE}
    PHYLOTIC_ENABLE_NANO=${PHYLOTIC_ENABLE_NANO}
    PHYLOTIC_ENABLE_FLASH_NEXT=${PHYLOTIC_ENABLE_FLASH_NEXT}
    PHYLOTIC_ENABLE_INKLING2=${PHYLOTIC_ENABLE_INKLING2}
    PHYLOTIC_ENABLE_AFMOE=${PHYLOTIC_ENABLE_AFMOE}
    PHYLOTIC_ENABLE_MINIMAX_M2=${PHYLOTIC_ENABLE_MINIMAX_M2}
)

target_include_directories(phylotic-server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_options(phylotic-server PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=$<IF:$<CONFIG:Debug>,/MTd,/MT>,/EHsc,/utf-8,/bigobj>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:$<IF:$<CONFIG:Debug>,/Od,/O2> /EHsc /utf-8 /bigobj>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>
)

target_link_libraries(phylotic-server PRIVATE
    CUDA::cudart
    CUDA::cublas
    $<$<PLATFORM_ID:Windows>:ws2_32;ole32;windowscodecs>
    $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
)

# =============================================================================
# Single-Pass `-Xptxas=-v` Capture + Runner Object Manifest (ZERO Duplicate Builds)
# =============================================================================
set(PHYLOTIC_PTXAS_LOG_DIR "${CMAKE_BINARY_DIR}/ptxas_logs")
set(PHYLOTIC_PTXAS_DENSE_HYBRID_LOG "${CMAKE_BINARY_DIR}/ptxas_dense_hybrid.log")
set(PHYLOTIC_PTXAS_NEMOCHONK_LOG "${CMAKE_BINARY_DIR}/ptxas_nemochonk.log")
set(PHYLOTIC_PTXAS_FLASH_NEXT_LOG "${CMAKE_BINARY_DIR}/ptxas_flash_next.log")
set(PHYLOTIC_PTXAS_INKLING2_LOG "${CMAKE_BINARY_DIR}/ptxas_inkling2.log")
set(PHYLOTIC_PTXAS_AFMOE_LOG "${CMAKE_BINARY_DIR}/ptxas_afmoe.log")
set(PHYLOTIC_PTXAS_MINIMAX_M2_LOG "${CMAKE_BINARY_DIR}/ptxas_minimax_m2.log")
set(PHYLOTIC_PTXAS_VISION_LOG "${CMAKE_BINARY_DIR}/ptxas_vision.log")

set(PHYLOTIC_PTXAS_QWEN4_OBJS "${PHYLOTIC_PTXAS_LOG_DIR}/qwen4.objs.txt")
set(PHYLOTIC_PTXAS_MUSE_OBJS "${PHYLOTIC_PTXAS_LOG_DIR}/muse.objs.txt")
set(PHYLOTIC_PTXAS_NANO_OBJS "${PHYLOTIC_PTXAS_LOG_DIR}/nano.objs.txt")
set(PHYLOTIC_PTXAS_FLASH_NEXT_OBJS "${PHYLOTIC_PTXAS_LOG_DIR}/flash_next.objs.txt")
set(PHYLOTIC_PTXAS_INKLING2_OBJS "${PHYLOTIC_PTXAS_LOG_DIR}/inkling2.objs.txt")
set(PHYLOTIC_PTXAS_AFMOE_OBJS "${PHYLOTIC_PTXAS_LOG_DIR}/afmoe.objs.txt")
set(PHYLOTIC_PTXAS_MINIMAX_M2_OBJS "${PHYLOTIC_PTXAS_LOG_DIR}/minimax_m2.objs.txt")
set(PHYLOTIC_PTXAS_VISION_OBJS "${PHYLOTIC_PTXAS_LOG_DIR}/vision.objs.txt")

function(_phylotic_json_escape raw_str out_var)
    string(REPLACE "\\" "\\\\" _s "${raw_str}")
    string(REPLACE "\"" "\\\"" _s "${_s}")
    set(${out_var} "${_s}" PARENT_SCOPE)
endfunction()

function(_phylotic_manifest_add_runner json_var runner_key out_log out_objs)
    set(_sources ${ARGN})
    _phylotic_json_escape("${out_log}" _log_esc)
    _phylotic_json_escape("${out_objs}" _objs_esc)
    set(_entry "{}")
    string(JSON _entry SET "${_entry}" "out_log" "\"${_log_esc}\"")
    string(JSON _entry SET "${_entry}" "out_objs" "\"${_objs_esc}\"")
    string(JSON _entry SET "${_entry}" "sources" "[]")
    set(_idx 0)
    foreach(_src IN LISTS _sources)
        _phylotic_json_escape("${_src}" _src_esc)
        string(JSON _entry SET "${_entry}" "sources" ${_idx} "\"${_src_esc}\"")
        math(EXPR _idx "${_idx} + 1")
    endforeach()
    set(_cur "${${json_var}}")
    string(JSON _cur SET "${_cur}" "runners" "${runner_key}" "${_entry}")
    set(${json_var} "${_cur}" PARENT_SCOPE)
endfunction()

if(PHYLOTIC_PTXAS_GATE)
    find_program(PHYLOTIC_CUOBJDUMP NAMES cuobjdump HINTS "${CUDAToolkit_BIN_DIR}")
    if(NOT PHYLOTIC_CUOBJDUMP)
        message(WARNING "Phylotic: cuobjdump not found; SASS [R+UR] check will rely on PATH lookup at CTest runtime")
    endif()

    target_compile_options(phylotic-runners PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
    )

    set(_ptxas_cuda_launcher
        "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ptxas_capture_launcher.py"
        "--log-dir" "${PHYLOTIC_PTXAS_LOG_DIR}"
        "--source-root" "${CMAKE_CURRENT_SOURCE_DIR}"
        "--"
    )
    if(_phylotic_sccache_active)
        list(APPEND _ptxas_cuda_launcher "${PHYLOTIC_SCCACHE_EXECUTABLE}")
    endif()
    set_target_properties(phylotic-runners PROPERTIES
        CUDA_COMPILER_LAUNCHER "${_ptxas_cuda_launcher}"
    )

    file(MAKE_DIRECTORY "${PHYLOTIC_PTXAS_LOG_DIR}")
    set(_ptxas_manifest_json "{}")
    _phylotic_json_escape("${PHYLOTIC_PTXAS_LOG_DIR}" _log_dir_esc)
    _phylotic_json_escape("${CMAKE_CURRENT_SOURCE_DIR}" _src_root_esc)
    string(JSON _ptxas_manifest_json SET "${_ptxas_manifest_json}" "log_dir" "\"${_log_dir_esc}\"")
    string(JSON _ptxas_manifest_json SET "${_ptxas_manifest_json}" "source_root" "\"${_src_root_esc}\"")
    string(JSON _ptxas_manifest_json SET "${_ptxas_manifest_json}" "runners" "{}")

    if(PHYLOTIC_ENABLE_QWEN4)
        _phylotic_manifest_add_runner(_ptxas_manifest_json "qwen4"
            "${PHYLOTIC_PTXAS_LOG}" "${PHYLOTIC_PTXAS_QWEN4_OBJS}" ${PHYLOTIC_QWEN4_SOURCES})
    endif()
    if(PHYLOTIC_ENABLE_MUSE)
        _phylotic_manifest_add_runner(_ptxas_manifest_json "muse"
            "${PHYLOTIC_PTXAS_DENSE_HYBRID_LOG}" "${PHYLOTIC_PTXAS_MUSE_OBJS}" ${PHYLOTIC_MUSE_SOURCES})
    endif()
    if(PHYLOTIC_ENABLE_NANO)
        _phylotic_manifest_add_runner(_ptxas_manifest_json "nano"
            "${PHYLOTIC_PTXAS_NEMOCHONK_LOG}" "${PHYLOTIC_PTXAS_NANO_OBJS}" ${PHYLOTIC_NANO_SOURCES})
    endif()
    if(PHYLOTIC_ENABLE_FLASH_NEXT)
        _phylotic_manifest_add_runner(_ptxas_manifest_json "flash_next"
            "${PHYLOTIC_PTXAS_FLASH_NEXT_LOG}" "${PHYLOTIC_PTXAS_FLASH_NEXT_OBJS}" ${PHYLOTIC_FLASH_NEXT_SOURCES})
    endif()
    if(PHYLOTIC_ENABLE_INKLING2)
        _phylotic_manifest_add_runner(_ptxas_manifest_json "inkling2"
            "${PHYLOTIC_PTXAS_INKLING2_LOG}" "${PHYLOTIC_PTXAS_INKLING2_OBJS}" ${PHYLOTIC_INKLING2_SOURCES})
    endif()
    if(PHYLOTIC_ENABLE_AFMOE)
        _phylotic_manifest_add_runner(_ptxas_manifest_json "afmoe"
            "${PHYLOTIC_PTXAS_AFMOE_LOG}" "${PHYLOTIC_PTXAS_AFMOE_OBJS}" ${PHYLOTIC_AFMOE_SOURCES})
    endif()
    if(PHYLOTIC_ENABLE_MINIMAX_M2)
        _phylotic_manifest_add_runner(_ptxas_manifest_json "minimax_m2"
            "${PHYLOTIC_PTXAS_MINIMAX_M2_LOG}" "${PHYLOTIC_PTXAS_MINIMAX_M2_OBJS}" ${PHYLOTIC_MINIMAX_M2_SOURCES})
    endif()
    _phylotic_manifest_add_runner(_ptxas_manifest_json "vision"
        "${PHYLOTIC_PTXAS_VISION_LOG}" "${PHYLOTIC_PTXAS_VISION_OBJS}" ${PHYLOTIC_VISION_SOURCES})

    set(PHYLOTIC_PTXAS_MANIFEST "${PHYLOTIC_PTXAS_LOG_DIR}/manifest.json")
    file(WRITE "${PHYLOTIC_PTXAS_MANIFEST}" "${_ptxas_manifest_json}\n")

    add_custom_command(TARGET phylotic-server POST_BUILD
        COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ptxas_capture_launcher.py"
            --aggregate
            --manifest "${PHYLOTIC_PTXAS_MANIFEST}"
        COMMENT "Aggregating single-pass -Xptxas=-v logs & runner object manifests"
        VERBATIM
    )

    # Backwards-compatible target alias (now backed by real phylotic-server build, zero duplicate nvcc calls)
    add_custom_target(phylotic_ptxas_report DEPENDS phylotic-server)
endif()

message(STATUS
    "Phylotic config: arch=sm_${CUDA_ARCH} | build_only=${_phylotic_build_only_norm} | "
    "tests=${PHYLOTIC_BUILD_TESTS} (scope=${PHYLOTIC_TEST_SCOPE}) | ptxas_gate=${PHYLOTIC_PTXAS_GATE}"
)

if(PHYLOTIC_BUILD_TESTS)
    enable_testing()

    set(_phylotic_inner_build_targets phylotic-server)

    function(phylotic_add_cpu_test name src tier model_labels)
        add_executable(${name} ${src})
        target_include_directories(${name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_compile_options(${name} PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:$<IF:$<CONFIG:Debug>,/Od,/O2> /EHsc /utf-8 /bigobj /UNDEBUG>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -UNDEBUG>
        )
        add_test(NAME ${name} COMMAND $<TARGET_FILE:${name}>)
        set_tests_properties(${name} PROPERTIES LABELS "${tier};${model_labels};cpu")
        if(tier STREQUAL "inner")
            list(APPEND _phylotic_inner_build_targets ${name})
            set(_phylotic_inner_build_targets "${_phylotic_inner_build_targets}" PARENT_SCOPE)
        endif()
    endfunction()

    function(phylotic_add_cuda_test name src tier model_labels)
        add_executable(${name} ${src})
        set_target_properties(${name} PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF
        )
        target_include_directories(${name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels
        )
        target_compile_options(${name} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=$<IF:$<CONFIG:Debug>,/MTd,/MT>,/EHsc,/utf-8,/bigobj,/UNDEBUG>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-UNDEBUG>
        )
        target_link_libraries(${name} PRIVATE
            CUDA::cudart
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )
        add_test(NAME ${name} COMMAND $<TARGET_FILE:${name}>)
        set_tests_properties(${name} PROPERTIES
            LABELS "${tier};${model_labels};gpu"
            RUN_SERIAL TRUE
            ENVIRONMENT_MODIFICATION "OPTC_USE_GDN_AB_T1_Y1=unset:"
        )
        if(tier STREQUAL "inner")
            list(APPEND _phylotic_inner_build_targets ${name})
            set(_phylotic_inner_build_targets "${_phylotic_inner_build_targets}" PARENT_SCOPE)
        endif()
    endfunction()

    phylotic_scope_enabled(core _scope_core)
    phylotic_scope_enabled(qwen4 _scope_qwen4)
    phylotic_scope_enabled(muse _scope_muse)
    phylotic_scope_enabled(nano _scope_nano)
    phylotic_scope_enabled(flash_next _scope_flash_next)
    phylotic_scope_enabled(inkling2 _scope_inkling2)
    phylotic_scope_enabled(afmoe _scope_afmoe)
    phylotic_scope_enabled(minimax_m2 _scope_minimax_m2)

    # =========================================================================
    # L0 — Pure CPU Contract, Exactness, Converter & Gate Self-Tests (inner)
    # =========================================================================
    if(_scope_core)
        phylotic_add_cpu_test(test_model_shape_meta tests/test_model_shape_meta.cpp inner core)

        add_executable(test_tokenizer tests/test_tokenizer.cpp)
        target_include_directories(test_tokenizer PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_compile_options(test_tokenizer PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:$<IF:$<CONFIG:Debug>,/Od,/O2> /EHsc /utf-8 /bigobj /UNDEBUG>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -UNDEBUG>
        )
        add_test(NAME test_tokenizer
            COMMAND $<TARGET_FILE:test_tokenizer>
                --tokenizer "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_tokenizer.json"
                --ref "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_tok_ref.json"
        )
        set_tests_properties(test_tokenizer PROPERTIES LABELS "inner;core;cpu")
        list(APPEND _phylotic_inner_build_targets test_tokenizer)

        phylotic_add_cpu_test(test_openai_tools_sse tests/test_openai_tools_sse.cpp inner core)
        target_link_libraries(test_openai_tools_sse PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )

        phylotic_add_cpu_test(test_phase_e_cockpit_cli tests/test_phase_e_cockpit_cli.cpp inner core)
        target_link_libraries(test_phase_e_cockpit_cli PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )

        add_executable(test_track_d_d5_logprobs_api
            tests/test_track_d_d5_logprobs_api.cpp
            src/runners/runner_factory.cpp
        )
        target_include_directories(test_track_d_d5_logprobs_api PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_compile_options(test_track_d_d5_logprobs_api PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:$<IF:$<CONFIG:Debug>,/Od,/O2> /EHsc /utf-8 /bigobj /UNDEBUG>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -UNDEBUG>
        )
        target_link_libraries(test_track_d_d5_logprobs_api PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )
        add_test(NAME test_track_d_d5_logprobs_api
            COMMAND $<TARGET_FILE:test_track_d_d5_logprobs_api>
                --tokenizer "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_tokenizer.json"
        )
        set_tests_properties(test_track_d_d5_logprobs_api PROPERTIES LABELS "inner;core;cpu")
        list(APPEND _phylotic_inner_build_targets test_track_d_d5_logprobs_api)

        add_executable(test_d5_p5_tok_and_json_fsm
            tests/test_d5_p5_tok_and_json_fsm.cpp
        )
        set_source_files_properties(tests/test_d5_p5_tok_and_json_fsm.cpp PROPERTIES
            LANGUAGE CUDA
        )
        set_target_properties(test_d5_p5_tok_and_json_fsm PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF
        )
        target_include_directories(test_d5_p5_tok_and_json_fsm PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels
        )
        target_compile_options(test_d5_p5_tok_and_json_fsm PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=$<IF:$<CONFIG:Debug>,/MTd,/MT>,/EHsc,/utf-8,/bigobj,/UNDEBUG>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-UNDEBUG>
        )
        target_link_libraries(test_d5_p5_tok_and_json_fsm PRIVATE
            CUDA::cudart
            $<$<PLATFORM_ID:Windows>:ws2_32>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )
        add_test(NAME test_d5_p5_tok_and_json_fsm
            COMMAND $<TARGET_FILE:test_d5_p5_tok_and_json_fsm>
                --fixtures-dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
        )
        set_tests_properties(test_d5_p5_tok_and_json_fsm PROPERTIES
            LABELS "inner;core;gpu"
            RUN_SERIAL TRUE
        )
        list(APPEND _phylotic_inner_build_targets test_d5_p5_tok_and_json_fsm)

        add_executable(test_grammar_collapsed_spec
            tests/test_grammar_collapsed_spec.cpp
        )
        target_include_directories(test_grammar_collapsed_spec PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_compile_options(test_grammar_collapsed_spec PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:/EHsc /utf-8 /bigobj /UNDEBUG>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>
        )
        add_test(NAME test_grammar_collapsed_spec
            COMMAND $<TARGET_FILE:test_grammar_collapsed_spec>
        )
        set_tests_properties(test_grammar_collapsed_spec PROPERTIES
            LABELS "inner;core;cpu"
        )
        list(APPEND _phylotic_inner_build_targets test_grammar_collapsed_spec)

        add_executable(test_grammar_spec_batch
            tests/test_grammar_spec_batch.cpp
        )
        target_include_directories(test_grammar_spec_batch PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_compile_options(test_grammar_spec_batch PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:/EHsc /utf-8 /bigobj /UNDEBUG>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>
        )
        add_test(NAME test_grammar_spec_batch
            COMMAND $<TARGET_FILE:test_grammar_spec_batch>
        )
        set_tests_properties(test_grammar_spec_batch PROPERTIES
            LABELS "inner;core;cpu"
        )
        list(APPEND _phylotic_inner_build_targets test_grammar_spec_batch)

        add_test(NAME py_phase_e_cli_selftest
            COMMAND ${Python3_EXECUTABLE} -m unittest "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_phase_e_cli.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_phase_e_cli_selftest PROPERTIES LABELS "inner;core;cpu")

        add_test(NAME py_d7_step5b_regression_gates
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_d7_step5b_regression_gates.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_d7_step5b_regression_gates PROPERTIES LABELS "inner;core;cpu")

        add_executable(test_runner_seam
            tests/test_runner_seam.cpp
            src/runners/runner_factory.cpp
        )
        target_include_directories(test_runner_seam PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_compile_options(test_runner_seam PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:$<IF:$<CONFIG:Debug>,/Od,/O2> /EHsc /utf-8 /bigobj /UNDEBUG>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -UNDEBUG>
        )
        target_link_libraries(test_runner_seam PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )
        add_test(NAME test_runner_seam
            COMMAND $<TARGET_FILE:test_runner_seam>
                --tokenizer "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_tokenizer.json"
        )
        set_tests_properties(test_runner_seam PROPERTIES LABELS "inner;core;cpu")
        list(APPEND _phylotic_inner_build_targets test_runner_seam)

        add_executable(test_sampled_spec_exactness tests/test_sampled_spec_exactness.cu)
        set_target_properties(test_sampled_spec_exactness PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF
        )
        target_include_directories(test_sampled_spec_exactness PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels
        )
        target_compile_options(test_sampled_spec_exactness PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=$<IF:$<CONFIG:Debug>,/MTd,/MT>,/EHsc,/utf-8,/bigobj,/UNDEBUG>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-UNDEBUG>
        )
        target_link_libraries(test_sampled_spec_exactness PRIVATE
            CUDA::cudart
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )
        add_test(NAME test_sampled_spec_exactness COMMAND $<TARGET_FILE:test_sampled_spec_exactness>)
        set_tests_properties(test_sampled_spec_exactness PROPERTIES LABELS "inner;core;cpu")
        list(APPEND _phylotic_inner_build_targets test_sampled_spec_exactness)

        add_test(NAME py_check_ptxas_gate_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_check_ptxas_gate_selftest PROPERTIES LABELS "inner;core;cpu")

        phylotic_add_cpu_test(test_bayesian_spec_controller tests/test_bayesian_spec_controller.cpp inner core)
        phylotic_add_cpu_test(test_disk_kv_cache tests/test_disk_kv_cache.cpp inner core)
        phylotic_add_cpu_test(test_radix_prefix_pool tests/test_radix_prefix_pool.cpp inner core)
        phylotic_add_cpu_test(test_mid_edit_heal tests/test_mid_edit_heal.cpp inner core)
        phylotic_add_cpu_test(test_kv_mode_validation tests/test_kv_mode_validation.cpp inner core)

        add_test(NAME py_convert_auto
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_convert_auto.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_convert_auto PROPERTIES LABELS "inner;core;cpu")

        # UD3.5 preserve_thinking audit, overthinking gate & agentic calibration mix
        phylotic_add_cpu_test(test_ud35_preserve_thinking tests/test_ud35_preserve_thinking.cpp inner core)
        target_link_libraries(test_ud35_preserve_thinking PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )

        add_test(NAME py_check_thinking_length_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_thinking_length.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_check_thinking_length_selftest PROPERTIES LABELS "inner;core;cpu")

        # Zero-Tax Inline Rank-1 Thinkingless Steering (L0 CPU + Python Extractor + L1 CUDA kernel)
        phylotic_add_cpu_test(test_thinkingless tests/test_thinkingless.cpp inner core)
        add_test(NAME py_extract_thinkingless_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/extract_thinkingless_rank1.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_extract_thinkingless_selftest PROPERTIES LABELS "inner;core;cpu")
        phylotic_add_cuda_test(test_rank1_steering tests/test_rank1_steering.cu inner core)

        add_test(NAME py_convert_auto_ud35
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_convert_auto_ud35.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_convert_auto_ud35 PROPERTIES LABELS "inner;core;cpu")

        phylotic_add_cpu_test(test_batch_scheduler tests/test_batch_scheduler.cpp inner core)
        target_link_libraries(test_batch_scheduler PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )

        phylotic_add_cpu_test(test_batch_scheduler_spec tests/test_batch_scheduler_spec.cpp inner core)
        target_link_libraries(test_batch_scheduler_spec PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )

        # Track D4 / E10 Pure-CPU Multimodal, Vision Section & Runner SDK Conformance Tests
        phylotic_add_cpu_test(test_vision_section tests/test_vision_section.cpp inner core)

        add_test(NAME py_pack_vision_jane
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pack_vision_jane.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_pack_vision_jane PROPERTIES
            LABELS "inner;core;cpu"
            ENVIRONMENT "OPTC_TEST_VISION_SECTION_BIN=$<TARGET_FILE:test_vision_section>"
        )

        phylotic_add_cpu_test(test_multimodal_api tests/test_multimodal_api.cpp inner core)
        target_link_libraries(test_multimodal_api PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )

        add_executable(test_runner_sdk_conformance
            tests/test_runner_sdk_conformance.cpp
            src/runners/runner_factory.cpp
            src/runners/template_runner_ref.cpp
        )
        target_include_directories(test_runner_sdk_conformance PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_compile_options(test_runner_sdk_conformance PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:$<IF:$<CONFIG:Debug>,/Od,/O2> /EHsc /utf-8 /bigobj /UNDEBUG>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -UNDEBUG>
        )
        target_link_libraries(test_runner_sdk_conformance PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32;ole32;windowscodecs>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )
        add_test(NAME test_runner_sdk_conformance COMMAND $<TARGET_FILE:test_runner_sdk_conformance>)
        set_tests_properties(test_runner_sdk_conformance PROPERTIES LABELS "inner;core;cpu")
        list(APPEND _phylotic_inner_build_targets test_runner_sdk_conformance)

        # Track E5: Native Blackwell MXFP4 (E2M1 g32 UE8M0) CPU/Packer/GPU tests
        phylotic_add_cpu_test(test_mxfp4_ue8m0_cpu tests/test_mxfp4_ue8m0_cpu.cpp inner core)
        phylotic_add_cpu_test(test_sparse_prefill_moe tests/test_sparse_prefill_moe.cpp inner core)
        add_test(NAME py_pack_mxfp4_jane_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_mxfp4_jane.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(py_pack_mxfp4_jane_selftest PROPERTIES LABELS "inner;core;cpu")
        phylotic_add_cuda_test(test_mxfp4_ue8m0_gpu tests/test_mxfp4_ue8m0_gpu.cu inner core)

        # Track B1/B4: Google Colab GPU drafter trainer & 3-band trace packager tests (CPU-only)
        add_test(NAME py_train_drafter_colab
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_train_drafter_colab.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(py_train_drafter_colab PROPERTIES
            LABELS "inner;core;cpu"
            ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
    endif()

    if(_scope_core OR _scope_nano)
        phylotic_add_cpu_test(test_phase2_tekken_meta tests/test_phase2_tekken_meta.cpp inner "core;nano")
        target_link_libraries(test_phase2_tekken_meta PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )
    endif()

    if(_scope_qwen4)
        add_test(NAME py_pack_optc_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_optc.py" --self-test
        )
        set_tests_properties(py_pack_optc_selftest PROPERTIES
            LABELS "inner;qwen4;cpu"
            SKIP_RETURN_CODE 77
        )

        add_test(NAME py_pack_jane_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_jane.py" --self-test-expert-order
        )
        set_tests_properties(py_pack_jane_selftest PROPERTIES LABELS "inner;qwen4;cpu")

        add_test(NAME py_pack_ple_df11_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_ple_df11.py" --self-test
        )
        set_tests_properties(py_pack_ple_df11_selftest PROPERTIES LABELS "inner;qwen4;cpu")

        add_test(NAME py_pack_drafter_dmtp_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_drafter_dmtp.py" --self-test
        )
        set_tests_properties(py_pack_drafter_dmtp_selftest PROPERTIES
            LABELS "inner;qwen4;cpu"
            SKIP_RETURN_CODE 77
        )

        add_test(NAME py_verify_golden_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_golden_qwen4.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_verify_golden_selftest PROPERTIES LABELS "inner;qwen4;cpu")
    endif()

    if(_scope_muse)
        add_test(NAME py_pack_muse_jane_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_muse_jane.py" --self-test
        )
        set_tests_properties(py_pack_muse_jane_selftest PROPERTIES LABELS "inner;muse;cpu")

        add_test(NAME py_gen_mini_muse_jane_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_muse_jane.py" --self-test
        )
        set_tests_properties(py_gen_mini_muse_jane_selftest PROPERTIES LABELS "inner;muse;cpu")

        add_test(NAME py_pack_muse_dflash2_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_muse_dflash2.py" --self-test
        )
        set_tests_properties(py_pack_muse_dflash2_selftest PROPERTIES LABELS "inner;muse;cpu")

        add_test(NAME py_gen_mini_muse_dflash2_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_muse_dflash2.py" --self-test
        )
        set_tests_properties(py_gen_mini_muse_dflash2_selftest PROPERTIES LABELS "inner;muse;cpu")
    endif()

    # =========================================================================
    # L1 — Single-Pass PTXAS Spill/Stack/SMEM + SASS [R+UR] Gates (inner)
    # =========================================================================
    if(PHYLOTIC_PTXAS_GATE)
        set(_cuobjdump_args "")
        if(PHYLOTIC_CUOBJDUMP)
            set(_cuobjdump_args --cuobjdump "${PHYLOTIC_CUOBJDUMP}")
        endif()

        if(PHYLOTIC_ENABLE_QWEN4 AND _scope_qwen4)
            add_test(NAME ptxas_spill_smem_gate
                COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                    --check "${PHYLOTIC_PTXAS_LOG}"
                    --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                    --check-dynamic-smem-audit
                    --check-sass-list "${PHYLOTIC_PTXAS_QWEN4_OBJS}"
                    ${_cuobjdump_args}
                    --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
            )
            set_tests_properties(ptxas_spill_smem_gate PROPERTIES
                LABELS "inner;qwen4;cpu;gpu"
            )
        endif()

        if(PHYLOTIC_ENABLE_MUSE AND _scope_muse)
            add_test(NAME ptxas_dense_hybrid_spill_smem_gate
                COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                    --check "${PHYLOTIC_PTXAS_DENSE_HYBRID_LOG}"
                    --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                    --check-dynamic-smem-audit
                    --check-sass-list "${PHYLOTIC_PTXAS_MUSE_OBJS}"
                    ${_cuobjdump_args}
                    --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
            )
            set_tests_properties(ptxas_dense_hybrid_spill_smem_gate PROPERTIES
                LABELS "inner;muse;cpu;gpu"
            )
        endif()

        if(PHYLOTIC_ENABLE_NANO AND _scope_nano)
            add_test(NAME ptxas_nemochonk_spill_smem_gate
                COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                    --check "${PHYLOTIC_PTXAS_NEMOCHONK_LOG}"
                    --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                    --check-dynamic-smem-audit
                    --check-sass-list "${PHYLOTIC_PTXAS_NANO_OBJS}"
                    ${_cuobjdump_args}
                    --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
            )
            set_tests_properties(ptxas_nemochonk_spill_smem_gate PROPERTIES
                LABELS "inner;nano;cpu;gpu"
            )
        endif()

        if(PHYLOTIC_ENABLE_FLASH_NEXT AND _scope_flash_next)
            add_test(NAME ptxas_flash_next_spill_smem_gate
                COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                    --check "${PHYLOTIC_PTXAS_FLASH_NEXT_LOG}"
                    --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                    --check-dynamic-smem-audit
                    --check-sass-list "${PHYLOTIC_PTXAS_FLASH_NEXT_OBJS}"
                    ${_cuobjdump_args}
                    --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
            )
            set_tests_properties(ptxas_flash_next_spill_smem_gate PROPERTIES
                LABELS "inner;flash_next;cpu;gpu"
            )
        endif()

        if(PHYLOTIC_ENABLE_INKLING2 AND _scope_inkling2)
            add_test(NAME ptxas_inkling2_spill_smem_gate
                COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                    --check "${PHYLOTIC_PTXAS_INKLING2_LOG}"
                    --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                    --check-dynamic-smem-audit
                    --check-sass-list "${PHYLOTIC_PTXAS_INKLING2_OBJS}"
                    ${_cuobjdump_args}
                    --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
            )
            set_tests_properties(ptxas_inkling2_spill_smem_gate PROPERTIES
                LABELS "inner;inkling2;cpu;gpu"
            )
        endif()

        if(PHYLOTIC_ENABLE_AFMOE AND _scope_afmoe)
            add_test(NAME ptxas_afmoe_spill_smem_gate
                COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                    --check "${PHYLOTIC_PTXAS_AFMOE_LOG}"
                    --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                    --check-dynamic-smem-audit
                    --check-sass-list "${PHYLOTIC_PTXAS_AFMOE_OBJS}"
                    ${_cuobjdump_args}
                    --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
            )
            set_tests_properties(ptxas_afmoe_spill_smem_gate PROPERTIES
                LABELS "inner;afmoe;cpu;gpu"
            )
        endif()

        if(PHYLOTIC_ENABLE_MINIMAX_M2 AND _scope_minimax_m2)
            add_test(NAME ptxas_minimax_m2_spill_smem_gate
                COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                    --check "${PHYLOTIC_PTXAS_MINIMAX_M2_LOG}"
                    --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                    --check-dynamic-smem-audit
                    --check-sass-list "${PHYLOTIC_PTXAS_MINIMAX_M2_OBJS}"
                    ${_cuobjdump_args}
                    --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
            )
            set_tests_properties(ptxas_minimax_m2_spill_smem_gate PROPERTIES
                LABELS "inner;minimax_m2;cpu;gpu"
            )
        endif()

        if(_scope_core)
            add_test(NAME ptxas_vision_spill_smem_gate
                COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                    --check "${PHYLOTIC_PTXAS_VISION_LOG}"
                    --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                    --check-dynamic-smem-audit
                    --check-sass-list "${PHYLOTIC_PTXAS_VISION_OBJS}"
                    ${_cuobjdump_args}
                    --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
            )
            set_tests_properties(ptxas_vision_spill_smem_gate PROPERTIES
                LABELS "inner;core;cpu;gpu"
            )
        endif()
    endif()

    # =========================================================================
    # L1 — CUDA Kernel Unit & Microbenchmark Suites (outer)
    # =========================================================================
    if(_scope_qwen4)
        phylotic_add_cuda_test(test_wave_z4a_plain_t1 tests/test_wave_z4a_plain_t1.cu outer qwen4)
        phylotic_add_cuda_test(test_wave_z4a_salvage_hc tests/test_wave_z4a_salvage_hc.cu outer qwen4)
        phylotic_add_cuda_test(test_wave_z4a_salvage_wddm tests/test_wave_z4a_salvage_wddm.cu outer qwen4)
        phylotic_add_cuda_test(test_wave_z4b_hc1_pdl tests/test_wave_z4b_hc1_pdl.cu outer qwen4)
        phylotic_add_cuda_test(test_wave_z4b_w1 tests/test_wave_z4b_w1.cu outer qwen4)
        phylotic_add_cuda_test(test_wave_z2_defect_kidx tests/test_wave_z2_defect_kidx.cu outer qwen4)
        phylotic_add_cuda_test(test_track_a_a3_defect_kv tests/test_track_a_a3_defect_kv.cu inner qwen4)
        phylotic_add_cuda_test(test_track_a_a7_vocab_coldkv tests/test_track_a_a7_vocab_coldkv.cu inner qwen4)
        phylotic_add_cuda_test(test_qsa_lsa_ward tests/test_qsa_lsa_ward.cu inner qwen4)
        phylotic_add_cuda_test(test_track_a_a5_gdn_qsa_tma tests/test_track_a_a5_gdn_qsa_tma.cu inner qwen4)
        phylotic_add_cuda_test(test_track_a_a2_moe_mixed_tm tests/test_track_a_a2_moe_mixed_tm.cu inner qwen4)
        phylotic_add_cuda_test(test_ple_df11_zipf tests/test_ple_df11_zipf.cu inner qwen4)
        phylotic_add_cuda_test(test_ple_tiered tests/test_ple_tiered.cu inner qwen4)
        add_test(NAME py_pack_ple_hot_tier_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_ple_hot_tier.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_pack_ple_hot_tier_selftest PROPERTIES LABELS "inner;core;cpu")
        phylotic_add_cuda_test(test_track_b_b5_loop_gate tests/test_track_b_b5_loop_gate.cu inner qwen4)
        phylotic_add_cuda_test(test_n2_kv_collapse tests/test_n2_kv_collapse.cu inner qwen4)
        target_sources(test_n2_kv_collapse PRIVATE src/runners/qwen4_lastkv_kernels.cu)
        add_test(NAME test_n2_kv_collapse_cpu
            COMMAND $<TARGET_FILE:test_n2_kv_collapse> --cpu-only
        )
        set_tests_properties(test_n2_kv_collapse_cpu PROPERTIES LABELS "inner;qwen4;cpu")
        phylotic_add_cuda_test(test_track_b_b2_tree_dedc tests/test_track_b_b2_tree_dedc.cu inner qwen4)
        phylotic_add_cuda_test(test_track_b_b1_eagle3_megakernel tests/test_track_b_b1_eagle3_megakernel.cu inner qwen4)
        add_test(NAME py_train_eagle3_b1_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/train_eagle3_b1.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_train_eagle3_b1_selftest PROPERTIES LABELS "inner;core;cpu")
        phylotic_add_cuda_test(test_track_b_b4_hydra_eagle tests/test_track_b_b4_hydra_eagle.cu inner qwen4)
        phylotic_add_cuda_test(test_track_b_b3_qsa_drafter_attn tests/test_track_b_b3_qsa_drafter_attn.cu inner qwen4)
        phylotic_add_cuda_test(test_track_b_b6_green_ctx_shadow tests/test_track_b_b6_green_ctx_shadow.cu inner qwen4)
        phylotic_add_cuda_test(test_track_b_b8_tier_c_codesign tests/test_track_b_b8_tier_c_codesign.cu inner qwen4)
        phylotic_add_cuda_test(test_b80_qwen4_moe_coalescing tests/test_b80_qwen4_moe_coalescing.cu inner qwen4)
        phylotic_add_cuda_test(test_track_b_b7_falsifiers tests/test_track_b_b7_falsifiers.cu inner qwen4)
        add_test(NAME py_train_tier_c_codesign_b8_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/train_tier_c_codesign_b8.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(py_train_tier_c_codesign_b8_selftest PROPERTIES LABELS "inner;core;cpu")
        add_test(NAME py_collect_onpolicy_traces_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/collect_onpolicy_traces.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_collect_onpolicy_traces_selftest PROPERTIES LABELS "inner;core;cpu")
        add_test(NAME py_train_dflash2_hydra_b4_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/train_dflash2_hydra_b4.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_train_dflash2_hydra_b4_selftest PROPERTIES LABELS "inner;core;cpu")
        add_test(NAME py_calibrate_defect_kv_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/calibrate_defect_kv.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_calibrate_defect_kv_selftest PROPERTIES LABELS "inner;core;cpu")
        add_test(NAME py_pack_vocab_block_v1_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_vocab_block_v1.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_pack_vocab_block_v1_selftest PROPERTIES LABELS "inner;core;cpu")
        phylotic_add_cuda_test(test_wave_z3_outgraph_gdn_pack tests/test_wave_z3_outgraph_gdn_pack.cu outer qwen4)
        phylotic_add_cuda_test(test_qsa_k4v4 tests/test_qsa_k4v4.cu outer qwen4)
        phylotic_add_cuda_test(test_qsa_nvfp4_k6v4 tests/test_qsa_nvfp4_k6v4.cu inner qwen4)
        phylotic_add_cuda_test(test_lastkv_adapter tests/test_lastkv_adapter.cu inner qwen4)
        add_test(NAME test_lastkv_adapter_cpu
            COMMAND $<TARGET_FILE:test_lastkv_adapter> --cpu-only
        )
        set_tests_properties(test_lastkv_adapter_cpu PROPERTIES LABELS "inner;qwen4;cpu")
        phylotic_add_cuda_test(test_lastkv_kernels tests/test_lastkv_kernels.cu inner qwen4)
        target_sources(test_lastkv_kernels PRIVATE src/runners/qwen4_lastkv_kernels.cu)
        add_test(NAME test_lastkv_kernels_cpu
            COMMAND $<TARGET_FILE:test_lastkv_kernels> --cpu-only
        )
        set_tests_properties(test_lastkv_kernels_cpu PROPERTIES LABELS "inner;qwen4;cpu")
        add_test(NAME py_pack_lastkv_jane_selftest
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_lastkv_jane.py" --self-test
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_pack_lastkv_jane_selftest PROPERTIES LABELS "inner;core;cpu")
        add_test(NAME py_test_lastkv_packer
            COMMAND ${Python3_EXECUTABLE} -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lastkv_packer.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_test_lastkv_packer PROPERTIES LABELS "inner;core;cpu")
        phylotic_add_cuda_test(test_qwen4_wave_z5_ops tests/test_qwen4_wave_z5_ops.cu outer qwen4)
        phylotic_add_cuda_test(test_wave_z8 tests/test_wave_z8.cu inner qwen4)
        phylotic_add_cuda_test(test_qwen4_batch_parity tests/test_qwen4_batch_parity.cu inner qwen4)
        target_sources(test_qwen4_batch_parity PRIVATE src/runners/qwen4_batch_kernels.cu)
        phylotic_add_cuda_test(test_track_d_qwen4_deepselect tests/test_track_d_qwen4_deepselect.cu inner qwen4)
        target_sources(test_track_d_qwen4_deepselect PRIVATE src/runners/qwen4_batch_kernels.cu src/runners/qwen4_lastkv_kernels.cu)
        set_tests_properties(test_track_d_qwen4_deepselect PROPERTIES
            FIXTURES_REQUIRED mini_jane_fixture
        )
        phylotic_add_cuda_test(test_qwen4_batch_cold_kv tests/test_qwen4_batch_cold_kv.cu inner qwen4)
        target_sources(test_qwen4_batch_cold_kv PRIVATE src/runners/qwen4_batch_kernels.cu src/runners/qwen4_lastkv_kernels.cu)
        phylotic_add_cuda_test(test_qwen4_topk_1pass tests/test_qwen4_topk_1pass.cu inner qwen4)
    endif()

    if(_scope_muse)
        phylotic_add_cuda_test(test_phase1_nvfp4_dense tests/test_phase1_nvfp4_dense.cu outer muse)
        phylotic_add_cuda_test(test_phase1_dense_hybrid_attn tests/test_phase1_dense_hybrid_attn.cu outer muse)
        phylotic_add_cuda_test(test_phase1b_dflash2 tests/test_phase1b_dflash2.cu outer muse)
        phylotic_add_cuda_test(test_m2_prefill_nvfp4 tests/test_m2_prefill_nvfp4.cu outer muse)
        phylotic_add_cuda_test(test_m2_t16_nvfp4 tests/test_m2_t16_nvfp4.cu outer muse)
        phylotic_add_cuda_test(test_m3_global_attn tests/test_m3_global_attn.cu outer muse)
        phylotic_add_cuda_test(test_m4_prefill_nvfp4 tests/test_m4_prefill_nvfp4.cu outer muse)
        phylotic_add_cuda_test(test_muse_wave_m5_swa_tree tests/test_muse_wave_m5_swa_tree.cu outer muse)
        phylotic_add_cuda_test(test_muse_wave_m5_global_tree tests/test_muse_wave_m5_global_tree.cu outer muse)
        phylotic_add_cuda_test(test_nvfp4_prmt_codec tests/test_nvfp4_prmt_codec.cu inner muse)
        phylotic_add_cuda_test(test_nvfp4_tma_m6 tests/test_nvfp4_tma_m6.cu outer muse)
        phylotic_add_cuda_test(test_muse_nvfp4_kv tests/test_muse_nvfp4_kv.cu outer muse)
        phylotic_add_cuda_test(test_muse_batch_parity tests/test_muse_batch_parity.cu inner muse)
        phylotic_add_cuda_test(test_muse_t32_m2_parity tests/test_muse_t32_m2_parity.cu inner muse)
    endif()

    if(_scope_nano)
        phylotic_add_cuda_test(test_phase2_exl3_mul1 tests/test_phase2_exl3_mul1.cu outer nano)
        phylotic_add_cuda_test(test_phase2_nemochonk_ops tests/test_phase2_nemochonk_ops.cu outer nano)
        phylotic_add_cuda_test(test_nemochonk_batch_parity tests/test_nemochonk_batch_parity.cu inner nano)
        target_sources(test_nemochonk_batch_parity PRIVATE src/runners/nemochonk_batch_kernels.cu)
        phylotic_add_cuda_test(test_track_d_nano_deepselect tests/test_track_d_nano_deepselect.cu inner nano)
        target_sources(test_track_d_nano_deepselect PRIVATE
            src/runners/nemochonk_ops_kernels.cu
            src/runners/nemochonk_batch_kernels.cu
        )
        phylotic_add_cuda_test(test_n8_prefill_parity tests/test_n8_prefill_parity.cu inner nano)
        target_sources(test_n8_prefill_parity PRIVATE
            src/runners/nemochonk_ops_kernels.cu
        )
    endif()

    if(_scope_flash_next)
        phylotic_add_cuda_test(test_phase3_ple_nvme_cache tests/test_phase3_ple_nvme_cache.cu outer flash_next)
        phylotic_add_cuda_test(test_phase3_k4v4_fp16_tail tests/test_phase3_k4v4_fp16_tail.cu outer flash_next)
        phylotic_add_cuda_test(test_phase3_flash_next_ops tests/test_phase3_flash_next_ops.cu outer flash_next)
        phylotic_add_cuda_test(test_fn_qsa_prefill_tc tests/test_fn_qsa_prefill_tc.cu inner flash_next)
        phylotic_add_cuda_test(test_flash_next_batch_parity tests/test_flash_next_batch_parity.cu inner flash_next)
        target_sources(test_flash_next_batch_parity PRIVATE
            src/runners/flash_next_batch_kernels.cu
            src/runners/flash_next_ops_kernels.cu
        )
        phylotic_add_cuda_test(test_track_d_flash_next_deepselect tests/test_track_d_flash_next_deepselect.cu inner flash_next)
        target_sources(test_track_d_flash_next_deepselect PRIVATE
            src/runners/flash_next_ops_kernels.cu
            src/runners/flash_next_batch_kernels.cu
        )
        phylotic_add_cuda_test(test_sparse_prefill_moe_gpu tests/test_sparse_prefill_moe_gpu.cu inner flash_next)
    endif()

    if(_scope_inkling2)
        phylotic_add_cuda_test(test_inkling2_ops tests/test_inkling2_ops.cu inner inkling2)
    endif()

    if(_scope_afmoe)
        phylotic_add_cuda_test(test_afmoe_ops tests/test_afmoe_ops.cu inner afmoe)
    endif()

    if(_scope_minimax_m2)
        phylotic_add_cuda_test(test_minimax_m2_ops tests/test_minimax_m2_ops.cu inner minimax_m2)
        target_sources(test_minimax_m2_ops PRIVATE src/runners/exl3_mcg_ops.cu)

        phylotic_add_cuda_test(test_minimax_m2_spec tests/test_minimax_m2_spec.cu inner minimax_m2)
        target_sources(test_minimax_m2_spec PRIVATE
            src/runners/minimax_m2_runner.cu
            src/runners/exl3_mcg_ops.cu
        )
        target_compile_definitions(test_minimax_m2_spec PRIVATE
            PHYLOTIC_ENABLE_QWEN4=0
            PHYLOTIC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        target_link_libraries(test_minimax_m2_spec PRIVATE CUDA::cublas)

        phylotic_add_cuda_test(test_exl3_mcg_cpu_exec tests/test_exl3_mcg_cpu_exec.cu inner minimax_m2)
        target_sources(test_exl3_mcg_cpu_exec PRIVATE src/runners/exl3_mcg_ops.cu)
        if(MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X86_64")
            set_source_files_properties(tests/test_exl3_mcg_cpu_exec.cu PROPERTIES
                COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/arch:AVX2>"
            )
        endif()
    endif()

    if(_scope_minimax_m2 OR _scope_afmoe)
        phylotic_add_cuda_test(test_d128_kv_codecs tests/test_d128_kv_codecs.cu inner "minimax_m2;afmoe")
    endif()

    if(_scope_nano OR _scope_flash_next)
        phylotic_add_cuda_test(test_b80_exl3_moe_coalescing tests/test_b80_exl3_moe_coalescing.cu inner nano)
        target_sources(test_b80_exl3_moe_coalescing PRIVATE
            src/runners/flash_next_ops_kernels.cu
        )
        set_tests_properties(test_b80_exl3_moe_coalescing PROPERTIES
            LABELS "inner;nano;flash_next;gpu"
        )
        phylotic_add_cuda_test(test_exl3_tc_microtile tests/test_exl3_tc_microtile.cu outer nano)
        set_tests_properties(test_exl3_tc_microtile PROPERTIES
            LABELS "outer;nano;gpu"
        )
        phylotic_add_cuda_test(test_nano_mxfp4_e2e tests/test_nano_mxfp4_e2e.cu inner nano)
        target_sources(test_nano_mxfp4_e2e PRIVATE
            src/runners/nemochonk_gemm_kernels.cu
            src/runners/nemochonk_ops_kernels.cu
        )
        set_tests_properties(test_nano_mxfp4_e2e PROPERTIES
            LABELS "inner;nano;gpu"
        )
    endif()

    if(_scope_core)
        phylotic_add_cuda_test(test_sampler_minp_z5 tests/test_sampler_minp_z5.cu outer core)
        phylotic_add_cuda_test(test_vmm_kv_arena tests/test_vmm_kv_arena.cu outer core)
        phylotic_add_cuda_test(test_paged_kv_pool tests/test_paged_kv_pool.cu inner core)
        phylotic_add_cuda_test(test_track_d_deepselect_v2 tests/test_track_d_deepselect_v2.cu inner core)
        phylotic_add_cuda_test(test_disk_kv_dma tests/test_disk_kv_dma.cu inner core)
        phylotic_add_cuda_test(test_cold_kv_tier3 tests/test_cold_kv_tier3.cu inner core)
        phylotic_add_cuda_test(test_tiered_moe_streaming tests/test_tiered_moe_streaming.cu inner core)
        add_test(NAME test_tiered_moe_streaming_cpu
            COMMAND $<TARGET_FILE:test_tiered_moe_streaming> --cpu-only
        )
        set_tests_properties(test_tiered_moe_streaming_cpu PROPERTIES LABELS "inner;core;cpu")
        phylotic_add_cuda_test(test_cold_kv_uva_bench tests/test_cold_kv_uva_bench.cu inner core)
        phylotic_add_cuda_test(test_l2_moe_arena tests/test_l2_moe_arena.cu inner core)
        set_source_files_properties(tests/test_vram_yield_prefix_mirror.cpp PROPERTIES LANGUAGE CUDA)
        phylotic_add_cuda_test(test_vram_yield_prefix_mirror tests/test_vram_yield_prefix_mirror.cpp inner core)
        target_link_libraries(test_vram_yield_prefix_mirror PRIVATE
            $<$<PLATFORM_ID:Windows>:ws2_32>
        )
        phylotic_add_cuda_test(test_d5_gpu_top_logprobs tests/test_d5_gpu_top_logprobs.cu inner core)
        phylotic_add_cuda_test(test_vision_vit_ops tests/test_vision_vit_ops.cu inner core)
        target_sources(test_vision_vit_ops PRIVATE src/vision/vision_encoder.cu)
        target_link_libraries(test_vision_vit_ops PRIVATE
            $<$<PLATFORM_ID:Windows>:ole32;windowscodecs>
        )
    endif()

    # =========================================================================
    # L2 — Synthetic 4L Mini-Model Real-GPU Smoke Tests
    #      Base per-runner smoke -> inner | Drafter variants -> outer
    # =========================================================================
    if(PHYLOTIC_ENABLE_QWEN4 AND _scope_qwen4)
        add_test(NAME gen_mini_jane_fixture
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_jane.py"
                --output "${CMAKE_BINARY_DIR}/test_tmp/qwen4_mini_m8.jane"
                --verify
        )
        set_tests_properties(gen_mini_jane_fixture PROPERTIES
            FIXTURES_SETUP mini_jane_fixture
            LABELS "inner;qwen4;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME phylotic_smoke_mini_gpu
            COMMAND $<TARGET_FILE:phylotic-server>
                --smoke-self-test
                --model "${CMAKE_BINARY_DIR}/test_tmp/qwen4_mini_m8.jane"
                --tokenizer "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_tokenizer.json"
        )
        set_tests_properties(phylotic_smoke_mini_gpu PROPERTIES
            FIXTURES_REQUIRED mini_jane_fixture
            LABELS "inner;qwen4;gpu"
            RUN_SERIAL TRUE
            ENVIRONMENT_MODIFICATION "OPTC_USE_GDN_AB_T1_Y1=unset:"
        )

        add_test(NAME py_qwen4_batch_e2e
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qwen4_batch_e2e.py"
                --server $<TARGET_FILE:phylotic-server>
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_qwen4_batch_e2e PROPERTIES
            LABELS "inner;qwen4;gpu"
            RUN_SERIAL TRUE
            ENVIRONMENT_MODIFICATION "OPTC_USE_GDN_AB_T1_Y1=unset:"
        )
    endif()

    if(PHYLOTIC_ENABLE_MUSE AND _scope_muse)
        add_test(NAME gen_mini_muse_jane_fixture
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_muse_jane.py"
                --output "${CMAKE_BINARY_DIR}/test_tmp/muse_mini.jane"
                --verify
        )
        set_tests_properties(gen_mini_muse_jane_fixture PROPERTIES
            FIXTURES_SETUP mini_muse_jane_fixture
            LABELS "inner;muse;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME phylotic_smoke_muse_mini_gpu
            COMMAND $<TARGET_FILE:phylotic-server>
                --smoke-self-test
                --model "${CMAKE_BINARY_DIR}/test_tmp/muse_mini.jane"
                --tokenizer "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_muse_tokenizer.json"
        )
        set_tests_properties(phylotic_smoke_muse_mini_gpu PROPERTIES
            FIXTURES_REQUIRED mini_muse_jane_fixture
            LABELS "inner;muse;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME py_muse_batch_e2e
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_muse_batch_e2e.py"
                --server $<TARGET_FILE:phylotic-server>
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_muse_batch_e2e PROPERTIES
            LABELS "inner;muse;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME gen_mini_muse_dflash2_fixture
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_muse_dflash2.py"
                --output "${CMAKE_BINARY_DIR}/test_tmp/muse_mini_dflash2.jane"
                --verify
        )
        set_tests_properties(gen_mini_muse_dflash2_fixture PROPERTIES
            FIXTURES_SETUP mini_muse_dflash2_fixture
            LABELS "outer;muse;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME phylotic_smoke_muse_mini_dflash2_gpu
            COMMAND $<TARGET_FILE:phylotic-server>
                --smoke-self-test
                --model "${CMAKE_BINARY_DIR}/test_tmp/muse_mini.jane"
                --drafter "${CMAKE_BINARY_DIR}/test_tmp/muse_mini_dflash2.jane"
                --tokenizer "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_muse_tokenizer.json"
        )
        set_tests_properties(phylotic_smoke_muse_mini_dflash2_gpu PROPERTIES
            FIXTURES_REQUIRED "mini_muse_jane_fixture;mini_muse_dflash2_fixture"
            LABELS "outer;muse;gpu"
            RUN_SERIAL TRUE
        )
    endif()

    if(PHYLOTIC_ENABLE_NANO AND _scope_nano)
        add_test(NAME gen_mini_nemochonk_jane_fixture
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_nemochonk_jane.py"
                --output "${CMAKE_BINARY_DIR}/test_tmp/nemochonk_mini.jane"
                --dflash2-out "${CMAKE_BINARY_DIR}/test_tmp/nemochonk_mini_dflash2.jane"
                --verify
        )
        set_tests_properties(gen_mini_nemochonk_jane_fixture PROPERTIES
            FIXTURES_SETUP mini_nemochonk_jane_fixture
            LABELS "inner;nano;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME phylotic_smoke_nemochonk_mini_gpu
            COMMAND $<TARGET_FILE:phylotic-server>
                --smoke-self-test
                --model "${CMAKE_BINARY_DIR}/test_tmp/nemochonk_mini.jane"
                --tokenizer "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_muse_tokenizer.json"
        )
        set_tests_properties(phylotic_smoke_nemochonk_mini_gpu PROPERTIES
            FIXTURES_REQUIRED mini_nemochonk_jane_fixture
            LABELS "inner;nano;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME py_nemochonk_batch_e2e
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemochonk_batch_e2e.py"
                --server $<TARGET_FILE:phylotic-server>
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_nemochonk_batch_e2e PROPERTIES
            LABELS "inner;nano;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME phylotic_smoke_nemochonk_mini_dflash2_gpu
            COMMAND $<TARGET_FILE:phylotic-server>
                --smoke-self-test
                --model "${CMAKE_BINARY_DIR}/test_tmp/nemochonk_mini.jane"
                --drafter "${CMAKE_BINARY_DIR}/test_tmp/nemochonk_mini_dflash2.jane"
                --tokenizer "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_muse_tokenizer.json"
        )
        set_tests_properties(phylotic_smoke_nemochonk_mini_dflash2_gpu PROPERTIES
            FIXTURES_REQUIRED mini_nemochonk_jane_fixture
            LABELS "outer;nano;gpu"
            RUN_SERIAL TRUE
        )
    endif()

    if(PHYLOTIC_ENABLE_FLASH_NEXT AND _scope_flash_next)
        add_test(NAME gen_mini_flash_next_fixture
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_flash_next.py"
                --output "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini.jane"
                --ple-out "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini_ng3.ple"
                --dflash2-out "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini_dflash2.jane"
                --verify
        )
        set_tests_properties(gen_mini_flash_next_fixture PROPERTIES
            FIXTURES_SETUP mini_flash_next_fixture
            LABELS "inner;flash_next;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME phylotic_smoke_flash_next_mini_gpu
            COMMAND $<TARGET_FILE:phylotic-server>
                --smoke-self-test
                --model "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini.jane"
                --ple-file "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini_ng3.ple"
                --tokenizer "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_tokenizer.json"
        )
        set_tests_properties(phylotic_smoke_flash_next_mini_gpu PROPERTIES
            FIXTURES_REQUIRED mini_flash_next_fixture
            LABELS "inner;flash_next;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME py_flash_next_batch_e2e
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_flash_next_batch_e2e.py"
                --server $<TARGET_FILE:phylotic-server>
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(py_flash_next_batch_e2e PROPERTIES
            LABELS "inner;flash_next;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME phylotic_smoke_flash_next_mini_dflash2_gpu
            COMMAND $<TARGET_FILE:phylotic-server>
                --smoke-self-test
                --model "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini.jane"
                --ple-file "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini_ng3.ple"
                --drafter "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini_dflash2.jane"
                --tokenizer "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/mini_tokenizer.json"
        )
        set_tests_properties(phylotic_smoke_flash_next_mini_dflash2_gpu PROPERTIES
            FIXTURES_REQUIRED mini_flash_next_fixture
            LABELS "outer;flash_next;gpu"
            RUN_SERIAL TRUE
        )
    endif()

    if(_scope_core AND _scope_qwen4 AND _scope_muse AND _scope_nano AND _scope_flash_next)
        phylotic_add_cuda_test(test_batch_spec_l1 tests/test_batch_spec_l1.cu inner "core;qwen4;muse;nano;flash_next")
        target_sources(test_batch_spec_l1 PRIVATE
            src/runners/qwen4_batch_kernels.cu
            src/runners/nemochonk_batch_kernels.cu
            src/runners/flash_next_batch_kernels.cu
        )
    endif()

    if(PHYLOTIC_ENABLE_QWEN4 AND PHYLOTIC_ENABLE_MUSE AND PHYLOTIC_ENABLE_NANO AND PHYLOTIC_ENABLE_FLASH_NEXT
       AND _scope_core AND _scope_qwen4 AND _scope_muse AND _scope_nano AND _scope_flash_next)
        add_executable(test_batch_spec_l2
            tests/test_batch_spec_l2.cpp
            $<TARGET_OBJECTS:phylotic-runners>
        )
        target_compile_definitions(test_batch_spec_l2 PRIVATE
            PHYLOTIC_ENABLE_QWEN4=${PHYLOTIC_ENABLE_QWEN4}
            PHYLOTIC_ENABLE_MUSE=${PHYLOTIC_ENABLE_MUSE}
            PHYLOTIC_ENABLE_NANO=${PHYLOTIC_ENABLE_NANO}
            PHYLOTIC_ENABLE_FLASH_NEXT=${PHYLOTIC_ENABLE_FLASH_NEXT}
        )
        target_include_directories(test_batch_spec_l2 PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CUDAToolkit_INCLUDE_DIRS}
        )
        target_compile_options(test_batch_spec_l2 PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:$<IF:$<CONFIG:Debug>,/Od,/O2> /EHsc /utf-8 /bigobj /UNDEBUG>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -UNDEBUG>
        )
        target_link_libraries(test_batch_spec_l2 PRIVATE
            CUDA::cudart
            CUDA::cublas
            $<$<PLATFORM_ID:Windows>:ws2_32;ole32;windowscodecs>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )
        add_test(NAME test_batch_spec_l2
            COMMAND $<TARGET_FILE:test_batch_spec_l2>
                --server $<TARGET_FILE:phylotic-server>
                --python "${Python3_EXECUTABLE}"
                --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
                --tmp-dir "${CMAKE_BINARY_DIR}/test_tmp/batch_spec_l2"
        )
        set_tests_properties(test_batch_spec_l2 PROPERTIES
            LABELS "inner;core;qwen4;muse;nano;flash_next;gpu"
            RUN_SERIAL TRUE
            ENVIRONMENT_MODIFICATION "OPTC_USE_GDN_AB_T1_Y1=unset:"
        )
        list(APPEND _phylotic_inner_build_targets test_batch_spec_l2)
    endif()

    if(PHYLOTIC_ENABLE_FLASH_NEXT AND _scope_flash_next)
        add_executable(test_e4c_had_fast_parity
            tests/test_e4c_had_fast_parity.cpp
            $<TARGET_OBJECTS:phylotic-runners>
        )
        target_compile_definitions(test_e4c_had_fast_parity PRIVATE
            PHYLOTIC_ENABLE_QWEN4=${PHYLOTIC_ENABLE_QWEN4}
            PHYLOTIC_ENABLE_MUSE=${PHYLOTIC_ENABLE_MUSE}
            PHYLOTIC_ENABLE_NANO=${PHYLOTIC_ENABLE_NANO}
            PHYLOTIC_ENABLE_FLASH_NEXT=${PHYLOTIC_ENABLE_FLASH_NEXT}
        )
        target_include_directories(test_e4c_had_fast_parity PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CUDAToolkit_INCLUDE_DIRS}
        )
        target_compile_options(test_e4c_had_fast_parity PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:$<IF:$<CONFIG:Debug>,/Od,/O2> /EHsc /utf-8 /bigobj /UNDEBUG>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -UNDEBUG>
        )
        target_link_libraries(test_e4c_had_fast_parity PRIVATE
            CUDA::cudart
            CUDA::cublas
            $<$<PLATFORM_ID:Windows>:ws2_32;ole32;windowscodecs>
            $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
        )
        add_test(NAME test_e4c_had_fast_parity COMMAND $<TARGET_FILE:test_e4c_had_fast_parity>)
        set_tests_properties(test_e4c_had_fast_parity PROPERTIES
            LABELS "inner;flash_next;gpu"
        )
        list(APPEND _phylotic_inner_build_targets test_e4c_had_fast_parity)
    endif()

    # Fast inner-loop build target: builds phylotic-server + inner test executables only
    add_custom_target(phylotic-inner DEPENDS ${_phylotic_inner_build_targets})
endif()
