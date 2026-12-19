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
"%NVCC%" -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas=-v ^
  -Xcompiler "/MT /EHsc /utf-8 /bigobj" ^
  -Iinclude -Ikernels ^
  src\phylotic_server.cu ^
  -lcublas -lcudart -lws2_32 ^
  -o build\phylotic-server.exe > build\ptxas_report.log 2>&1
if errorlevel 1 (
    type build\ptxas_report.log
    exit /b 1
)
if exist tokenizer.json (
    build\phylotic-server.exe --smoke-self-test --tokenizer tokenizer.json
) else (
    echo [BUILD OK] build\phylotic-server.exe built cleanly ^(ptxas log: build\ptxas_report.log^). Run with --smoke-self-test --tokenizer ^<path\to\tokenizer.json^> to self-test.
)
