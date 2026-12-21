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

find_package(CUDAToolkit REQUIRED)

add_executable(phylotic-server
    src/phylotic_server.cpp
    src/runners/runner_factory.cpp
    src/runners/qwen4_runner.cu
    src/runners/dense_hybrid_runner.cu
    src/runners/nemochonk_runner.cu
    src/runners/flash_next_runner.cu
)

set_target_properties(phylotic-server PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

target_include_directories(phylotic-server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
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
    $<$<PLATFORM_ID:Windows>:ws2_32>
    $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
)

option(PHYLOTIC_BUILD_TESTS "Enable CTest L0/L1/L2 CPU, CUDA kernel, and smoke test targets" OFF)
option(PHYLOTIC_PTXAS_GATE "Capture nvcc -Xptxas=-v report and register ptxas_spill_smem_gate CTest" OFF)
set(PHYLOTIC_PTXAS_LOG "${CMAKE_BINARY_DIR}/ptxas_report.log" CACHE FILEPATH
    "Path to nvcc -Xptxas=-v log checked by ptxas_spill_smem_gate")

if(PHYLOTIC_BUILD_TESTS)
    enable_testing()
    find_package(Python3 COMPONENTS Interpreter REQUIRED)

    function(phylotic_add_cpu_test name src)
        add_executable(${name} ${src})
        target_include_directories(${name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_compile_options(${name} PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:$<IF:$<CONFIG:Debug>,/Od,/O2> /EHsc /utf-8 /bigobj /UNDEBUG>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -UNDEBUG>
        )
        add_test(NAME ${name} COMMAND $<TARGET_FILE:${name}>)
        set_tests_properties(${name} PROPERTIES LABELS "cpu")
    endfunction()

    function(phylotic_add_cuda_test name src)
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
            LABELS "gpu"
            RUN_SERIAL TRUE
            ENVIRONMENT_MODIFICATION "OPTC_USE_GDN_AB_T1_Y1=unset:"
        )
    endfunction()

    # =========================================================================
    # L0 — Pure CPU Contract, Exactness, Converter & Gate Self-Tests
    # =========================================================================
    phylotic_add_cpu_test(test_model_shape_meta tests/test_model_shape_meta.cpp)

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
    set_tests_properties(test_tokenizer PROPERTIES LABELS "cpu")

    phylotic_add_cpu_test(test_openai_tools_sse tests/test_openai_tools_sse.cpp)
    target_link_libraries(test_openai_tools_sse PRIVATE
        $<$<PLATFORM_ID:Windows>:ws2_32>
        $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
    )

    phylotic_add_cpu_test(test_phase2_tekken_meta tests/test_phase2_tekken_meta.cpp)
    target_link_libraries(test_phase2_tekken_meta PRIVATE
        $<$<PLATFORM_ID:Windows>:ws2_32>
        $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
    )

    phylotic_add_cpu_test(test_phase_e_cockpit_cli tests/test_phase_e_cockpit_cli.cpp)
    target_link_libraries(test_phase_e_cockpit_cli PRIVATE
        $<$<PLATFORM_ID:Windows>:ws2_32>
        $<$<NOT:$<PLATFORM_ID:Windows>>:pthread>
    )

    add_test(NAME py_phase_e_cli_selftest
        COMMAND ${Python3_EXECUTABLE} -m unittest "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_phase_e_cli.py"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(py_phase_e_cli_selftest PROPERTIES LABELS "cpu")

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
    set_tests_properties(test_runner_seam PROPERTIES LABELS "cpu")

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
    set_tests_properties(test_sampled_spec_exactness PROPERTIES LABELS "cpu")

    add_test(NAME py_pack_optc_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_optc.py" --self-test
    )
    set_tests_properties(py_pack_optc_selftest PROPERTIES
        LABELS "cpu"
        SKIP_RETURN_CODE 77
    )

    add_test(NAME py_pack_jane_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_jane.py" --self-test-expert-order
    )
    set_tests_properties(py_pack_jane_selftest PROPERTIES LABELS "cpu")

    add_test(NAME py_pack_muse_jane_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_muse_jane.py" --self-test
    )
    set_tests_properties(py_pack_muse_jane_selftest PROPERTIES LABELS "cpu")

    add_test(NAME py_gen_mini_muse_jane_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_muse_jane.py" --self-test
    )
    set_tests_properties(py_gen_mini_muse_jane_selftest PROPERTIES LABELS "cpu")

    add_test(NAME py_pack_muse_dflash2_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_muse_dflash2.py" --self-test
    )
    set_tests_properties(py_pack_muse_dflash2_selftest PROPERTIES LABELS "cpu")

    add_test(NAME py_gen_mini_muse_dflash2_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_muse_dflash2.py" --self-test
    )
    set_tests_properties(py_gen_mini_muse_dflash2_selftest PROPERTIES LABELS "cpu")

    add_test(NAME py_pack_ple_df11_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_ple_df11.py" --self-test
    )
    set_tests_properties(py_pack_ple_df11_selftest PROPERTIES LABELS "cpu")

    add_test(NAME py_pack_drafter_dmtp_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pack_drafter_dmtp.py" --self-test
    )
    set_tests_properties(py_pack_drafter_dmtp_selftest PROPERTIES
        LABELS "cpu"
        SKIP_RETURN_CODE 77
    )

    add_test(NAME py_check_ptxas_gate_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py" --self-test
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(py_check_ptxas_gate_selftest PROPERTIES LABELS "cpu")

    add_test(NAME py_verify_golden_selftest
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_golden_qwen4.py" --self-test
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(py_verify_golden_selftest PROPERTIES LABELS "cpu")

    # =========================================================================
    # L1 — Empirical ptxas Spill/Stack/SMEM Gate + CUDA Kernel Unit Tests
    # =========================================================================
    if(PHYLOTIC_PTXAS_GATE)
        file(GLOB PHYLOTIC_PTXAS_HEADERS
            "${CMAKE_CURRENT_SOURCE_DIR}/include/optc/*.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cuh"
        )
        set(_ptxas_nvcc_common_args
            "-O3" "-std=c++20" "-arch=sm_${CUDA_ARCH}" "--use_fast_math" "-Xptxas=-v"
            "-ccbin" "${CMAKE_CXX_COMPILER}"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/kernels"
        )
        if(MSVC)
            list(APPEND _ptxas_nvcc_common_args "-Xcompiler" "/MT /EHsc /utf-8 /bigobj")
        endif()
        set(_ptxas_nvcc_args ${_ptxas_nvcc_common_args}
            "-c" "${CMAKE_CURRENT_SOURCE_DIR}/src/runners/qwen4_runner.cu"
            "-o" "${CMAKE_BINARY_DIR}/phylotic_ptxas_probe.o"
        )
        set(PHYLOTIC_PTXAS_DENSE_HYBRID_LOG "${CMAKE_BINARY_DIR}/ptxas_dense_hybrid.log")
        set(_ptxas_dense_hybrid_args ${_ptxas_nvcc_common_args}
            "-c" "${CMAKE_CURRENT_SOURCE_DIR}/src/runners/dense_hybrid_runner.cu"
            "-o" "${CMAKE_BINARY_DIR}/phylotic_ptxas_dense_hybrid_probe.o"
        )
        set(PHYLOTIC_PTXAS_NEMOCHONK_LOG "${CMAKE_BINARY_DIR}/ptxas_nemochonk.log")
        set(_ptxas_nemochonk_args ${_ptxas_nvcc_common_args}
            "-c" "${CMAKE_CURRENT_SOURCE_DIR}/src/runners/nemochonk_runner.cu"
            "-o" "${CMAKE_BINARY_DIR}/phylotic_ptxas_nemochonk_probe.o"
        )
        set(PHYLOTIC_PTXAS_FLASH_NEXT_LOG "${CMAKE_BINARY_DIR}/ptxas_flash_next.log")
        set(_ptxas_flash_next_args ${_ptxas_nvcc_common_args}
            "-c" "${CMAKE_CURRENT_SOURCE_DIR}/src/runners/flash_next_runner.cu"
            "-o" "${CMAKE_BINARY_DIR}/phylotic_ptxas_flash_next_probe.o"
        )
        add_custom_command(
            OUTPUT "${PHYLOTIC_PTXAS_LOG}"
            COMMAND ${Python3_EXECUTABLE} -c
                "import pathlib, subprocess, sys; log = pathlib.Path(sys.argv[1]); log.parent.mkdir(parents=True, exist_ok=True); r = subprocess.run(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace'); log.write_text(r.stdout, encoding='utf-8'); (sys.stderr.write(r.stdout) if r.returncode != 0 else None); sys.exit(r.returncode)"
                "${PHYLOTIC_PTXAS_LOG}"
                "${CMAKE_CUDA_COMPILER}"
                ${_ptxas_nvcc_args}
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/src/runners/qwen4_runner.cu"
                ${PHYLOTIC_PTXAS_HEADERS}
            COMMENT "Capturing nvcc -Xptxas=-v report -> ${PHYLOTIC_PTXAS_LOG}"
            VERBATIM
        )
        add_custom_command(
            OUTPUT "${PHYLOTIC_PTXAS_DENSE_HYBRID_LOG}"
            COMMAND ${Python3_EXECUTABLE} -c
                "import pathlib, subprocess, sys; log = pathlib.Path(sys.argv[1]); log.parent.mkdir(parents=True, exist_ok=True); r = subprocess.run(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace'); log.write_text(r.stdout, encoding='utf-8'); (sys.stderr.write(r.stdout) if r.returncode != 0 else None); sys.exit(r.returncode)"
                "${PHYLOTIC_PTXAS_DENSE_HYBRID_LOG}"
                "${CMAKE_CUDA_COMPILER}"
                ${_ptxas_dense_hybrid_args}
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/src/runners/dense_hybrid_runner.cu"
                ${PHYLOTIC_PTXAS_HEADERS}
            COMMENT "Capturing nvcc -Xptxas=-v report (dense_hybrid_runner) -> ${PHYLOTIC_PTXAS_DENSE_HYBRID_LOG}"
            VERBATIM
        )
        add_custom_command(
            OUTPUT "${PHYLOTIC_PTXAS_NEMOCHONK_LOG}"
            COMMAND ${Python3_EXECUTABLE} -c
                "import pathlib, subprocess, sys; log = pathlib.Path(sys.argv[1]); log.parent.mkdir(parents=True, exist_ok=True); r = subprocess.run(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace'); log.write_text(r.stdout, encoding='utf-8'); (sys.stderr.write(r.stdout) if r.returncode != 0 else None); sys.exit(r.returncode)"
                "${PHYLOTIC_PTXAS_NEMOCHONK_LOG}"
                "${CMAKE_CUDA_COMPILER}"
                ${_ptxas_nemochonk_args}
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/src/runners/nemochonk_runner.cu"
                ${PHYLOTIC_PTXAS_HEADERS}
            COMMENT "Capturing nvcc -Xptxas=-v report (nemochonk_runner) -> ${PHYLOTIC_PTXAS_NEMOCHONK_LOG}"
            VERBATIM
        )
        add_custom_command(
            OUTPUT "${PHYLOTIC_PTXAS_FLASH_NEXT_LOG}"
            COMMAND ${Python3_EXECUTABLE} -c
                "import pathlib, subprocess, sys; log = pathlib.Path(sys.argv[1]); log.parent.mkdir(parents=True, exist_ok=True); r = subprocess.run(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace'); log.write_text(r.stdout, encoding='utf-8'); (sys.stderr.write(r.stdout) if r.returncode != 0 else None); sys.exit(r.returncode)"
                "${PHYLOTIC_PTXAS_FLASH_NEXT_LOG}"
                "${CMAKE_CUDA_COMPILER}"
                ${_ptxas_flash_next_args}
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/src/runners/flash_next_runner.cu"
                ${PHYLOTIC_PTXAS_HEADERS}
            COMMENT "Capturing nvcc -Xptxas=-v report (flash_next_runner) -> ${PHYLOTIC_PTXAS_FLASH_NEXT_LOG}"
            VERBATIM
        )
        add_custom_target(phylotic_ptxas_report ALL DEPENDS
            "${PHYLOTIC_PTXAS_LOG}"
            "${PHYLOTIC_PTXAS_DENSE_HYBRID_LOG}"
            "${PHYLOTIC_PTXAS_NEMOCHONK_LOG}"
            "${PHYLOTIC_PTXAS_FLASH_NEXT_LOG}"
        )

        add_test(NAME ptxas_spill_smem_gate
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                --check "${PHYLOTIC_PTXAS_LOG}"
                --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                --check-dynamic-smem-audit
                --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(ptxas_spill_smem_gate PROPERTIES
            LABELS "cpu;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME ptxas_dense_hybrid_spill_smem_gate
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                --check "${PHYLOTIC_PTXAS_DENSE_HYBRID_LOG}"
                --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                --check-dynamic-smem-audit
                --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(ptxas_dense_hybrid_spill_smem_gate PROPERTIES
            LABELS "cpu;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME ptxas_nemochonk_spill_smem_gate
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                --check "${PHYLOTIC_PTXAS_NEMOCHONK_LOG}"
                --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                --check-dynamic-smem-audit
                --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(ptxas_nemochonk_spill_smem_gate PROPERTIES
            LABELS "cpu;gpu"
            RUN_SERIAL TRUE
        )

        add_test(NAME ptxas_flash_next_spill_smem_gate
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_gate.py"
                --check "${PHYLOTIC_PTXAS_FLASH_NEXT_LOG}"
                --budgets "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/ptxas_budgets.json"
                --check-dynamic-smem-audit
                --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(ptxas_flash_next_spill_smem_gate PROPERTIES
            LABELS "cpu;gpu"
            RUN_SERIAL TRUE
        )
    endif()

    phylotic_add_cuda_test(test_wave_z4a_plain_t1 tests/test_wave_z4a_plain_t1.cu)
    phylotic_add_cuda_test(test_wave_z4a_salvage_hc tests/test_wave_z4a_salvage_hc.cu)
    phylotic_add_cuda_test(test_wave_z4a_salvage_wddm tests/test_wave_z4a_salvage_wddm.cu)
    phylotic_add_cuda_test(test_wave_z4b_hc1_pdl tests/test_wave_z4b_hc1_pdl.cu)
    phylotic_add_cuda_test(test_wave_z4b_w1 tests/test_wave_z4b_w1.cu)
    phylotic_add_cuda_test(test_wave_z2_defect_kidx tests/test_wave_z2_defect_kidx.cu)
    phylotic_add_cuda_test(test_wave_z3_outgraph_gdn_pack tests/test_wave_z3_outgraph_gdn_pack.cu)
    phylotic_add_cuda_test(test_qsa_k4v4 tests/test_qsa_k4v4.cu)
    phylotic_add_cuda_test(test_phase1_nvfp4_dense tests/test_phase1_nvfp4_dense.cu)
    phylotic_add_cuda_test(test_phase1_dense_hybrid_attn tests/test_phase1_dense_hybrid_attn.cu)
    phylotic_add_cuda_test(test_phase1b_dflash2 tests/test_phase1b_dflash2.cu)
    phylotic_add_cuda_test(test_m2_prefill_nvfp4 tests/test_m2_prefill_nvfp4.cu)
    phylotic_add_cuda_test(test_m2_t16_nvfp4 tests/test_m2_t16_nvfp4.cu)
    phylotic_add_cuda_test(test_m3_global_attn tests/test_m3_global_attn.cu)
    phylotic_add_cuda_test(test_m4_prefill_nvfp4 tests/test_m4_prefill_nvfp4.cu)
    phylotic_add_cuda_test(test_phase2_exl3_mul1 tests/test_phase2_exl3_mul1.cu)
    phylotic_add_cuda_test(test_phase2_nemochonk_ops tests/test_phase2_nemochonk_ops.cu)
    phylotic_add_cuda_test(test_phase3_ple_nvme_cache tests/test_phase3_ple_nvme_cache.cu)
    phylotic_add_cuda_test(test_phase3_k4v4_fp16_tail tests/test_phase3_k4v4_fp16_tail.cu)
    phylotic_add_cuda_test(test_phase3_flash_next_ops tests/test_phase3_flash_next_ops.cu)
    phylotic_add_cuda_test(test_muse_wave_m5_swa_tree tests/test_muse_wave_m5_swa_tree.cu)
    phylotic_add_cuda_test(test_muse_wave_m5_global_tree tests/test_muse_wave_m5_global_tree.cu)
    phylotic_add_cuda_test(test_sampler_minp_z5 tests/test_sampler_minp_z5.cu)
    phylotic_add_cuda_test(test_qwen4_wave_z5_ops tests/test_qwen4_wave_z5_ops.cu)

    # =========================================================================
    # L2 — Synthetic 4L Mini-Model Real-GPU Smoke Tests (Checks 1-11)
    # =========================================================================
    add_test(NAME gen_mini_jane_fixture
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_jane.py"
            --output "${CMAKE_BINARY_DIR}/test_tmp/qwen4_mini_m8.jane"
            --verify
    )
    set_tests_properties(gen_mini_jane_fixture PROPERTIES
        FIXTURES_SETUP mini_jane_fixture
        LABELS "gpu"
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
        LABELS "gpu"
        RUN_SERIAL TRUE
        ENVIRONMENT_MODIFICATION "OPTC_USE_GDN_AB_T1_Y1=unset:"
    )

    add_test(NAME gen_mini_muse_jane_fixture
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_muse_jane.py"
            --output "${CMAKE_BINARY_DIR}/test_tmp/muse_mini.jane"
            --verify
    )
    set_tests_properties(gen_mini_muse_jane_fixture PROPERTIES
        FIXTURES_SETUP mini_muse_jane_fixture
        LABELS "gpu"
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
        LABELS "gpu"
        RUN_SERIAL TRUE
    )

    add_test(NAME gen_mini_muse_dflash2_fixture
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_muse_dflash2.py"
            --output "${CMAKE_BINARY_DIR}/test_tmp/muse_mini_dflash2.jane"
            --verify
    )
    set_tests_properties(gen_mini_muse_dflash2_fixture PROPERTIES
        FIXTURES_SETUP mini_muse_dflash2_fixture
        LABELS "gpu"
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
        LABELS "gpu"
        RUN_SERIAL TRUE
    )

    add_test(NAME gen_mini_nemochonk_jane_fixture
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_nemochonk_jane.py"
            --output "${CMAKE_BINARY_DIR}/test_tmp/nemochonk_mini.jane"
            --dflash2-out "${CMAKE_BINARY_DIR}/test_tmp/nemochonk_mini_dflash2.jane"
            --verify
    )
    set_tests_properties(gen_mini_nemochonk_jane_fixture PROPERTIES
        FIXTURES_SETUP mini_nemochonk_jane_fixture
        LABELS "gpu"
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
        LABELS "gpu"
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
        LABELS "gpu"
        RUN_SERIAL TRUE
    )

    add_test(NAME gen_mini_flash_next_fixture
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_mini_flash_next.py"
            --output "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini.jane"
            --ple-out "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini_ng3.ple"
            --dflash2-out "${CMAKE_BINARY_DIR}/test_tmp/flash_next_mini_dflash2.jane"
            --verify
    )
    set_tests_properties(gen_mini_flash_next_fixture PROPERTIES
        FIXTURES_SETUP mini_flash_next_fixture
        LABELS "gpu"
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
        LABELS "gpu"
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
        LABELS "gpu"
        RUN_SERIAL TRUE
    )
endif()
