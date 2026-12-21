@echo off
setlocal
if not defined VCINSTALLDIR (
    for %%V in (18 2022) do (
        for %%E in (Community Professional Enterprise BuildTools) do (
            if exist "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" (
                call "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
                goto :vc_ok
            )
        )
    )
)
:vc_ok
set NVCC=nvcc
where nvcc >nul 2>&1 || (
    for %%C in (13.2 13.1 13.0 12.8) do (
        if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%%C\bin\nvcc.exe" (
            set "NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%%C\bin\nvcc.exe"
            goto :nvcc_ok
        )
    )
)
:nvcc_ok
if not exist build mkdir build

echo [BUILD 1/7] Compiling CUDA TU src\runners\qwen4_runner.cu ^(sm_120a, -rdc=false, /MT^)...
"%NVCC%" -c -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas=-v ^
  -Xcompiler "/MT /EHsc /utf-8 /bigobj" ^
  -Iinclude -Ikernels ^
  src\runners\qwen4_runner.cu ^
  -o build\qwen4_runner.obj > build\ptxas_report.log 2>&1
if errorlevel 1 (
    type build\ptxas_report.log
    exit /b 1
)

echo [BUILD 2/7] Compiling CUDA TU src\runners\dense_hybrid_runner.cu ^(sm_120a, -rdc=false, /MT^)...
"%NVCC%" -c -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas=-v ^
  -Xcompiler "/MT /EHsc /utf-8 /bigobj" ^
  -Iinclude -Ikernels ^
  src\runners\dense_hybrid_runner.cu ^
  -o build\dense_hybrid_runner.obj > build\ptxas_dense_hybrid.log 2>&1
if errorlevel 1 (
    type build\ptxas_dense_hybrid.log
    exit /b 1
)

echo [BUILD 3/7] Compiling CUDA TU src\runners\nemochonk_runner.cu ^(sm_120a, -rdc=false, /MT^)...
"%NVCC%" -c -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas=-v ^
  -Xcompiler "/MT /EHsc /utf-8 /bigobj" ^
  -Iinclude -Ikernels ^
  src\runners\nemochonk_runner.cu ^
  -o build\nemochonk_runner.obj > build\ptxas_nemochonk.log 2>&1
if errorlevel 1 (
    type build\ptxas_nemochonk.log
    exit /b 1
)

echo [BUILD 4/7] Compiling CUDA TU src\runners\flash_next_runner.cu ^(sm_120a, -rdc=false, /MT^)...
"%NVCC%" -c -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas=-v ^
  -Xcompiler "/MT /EHsc /utf-8 /bigobj" ^
  -Iinclude -Ikernels ^
  src\runners\flash_next_runner.cu ^
  -o build\flash_next_runner.obj > build\ptxas_flash_next.log 2>&1
if errorlevel 1 (
    type build\ptxas_flash_next.log
    exit /b 1
)

echo [BUILD 5/7] Compiling CPU TU src\phylotic_server.cpp ^(/MT, zero CUDA^)...
cl /nologo /O2 /std:c++20 /EHsc /utf-8 /bigobj /MT /Iinclude /c src\phylotic_server.cpp /Fo:build\phylotic_server.obj
if errorlevel 1 exit /b 1

echo [BUILD 6/7] Compiling CPU TU src\runners\runner_factory.cpp ^(/MT, zero CUDA^)...
cl /nologo /O2 /std:c++20 /EHsc /utf-8 /bigobj /MT /Iinclude /c src\runners\runner_factory.cpp /Fo:build\runner_factory.obj
if errorlevel 1 exit /b 1

echo [BUILD 7/7] Linking build\phylotic-server.exe via nvcc ^(/MT^)...
"%NVCC%" -Xcompiler "/MT" ^
  build\phylotic_server.obj build\runner_factory.obj build\qwen4_runner.obj build\dense_hybrid_runner.obj build\nemochonk_runner.obj build\flash_next_runner.obj ^
  -lcublas -lcudart -lws2_32 ^
  -o build\phylotic-server.exe
if errorlevel 1 exit /b 1

if exist tokenizer.json (
    build\phylotic-server.exe --smoke-self-test --tokenizer tokenizer.json
) else (
    echo [BUILD OK] build\phylotic-server.exe built cleanly ^(ptxas logs: build\ptxas_report.log, build\ptxas_dense_hybrid.log, build\ptxas_nemochonk.log, build\ptxas_flash_next.log^). Run with --smoke-self-test --tokenizer ^<path\to\tokenizer.json^> to self-test.
)
