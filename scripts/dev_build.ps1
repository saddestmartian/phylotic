<#
.SYNOPSIS
    Fast Windows Ninja + VS vcvars64 + CUDA 13.2 + sccache developer build & CTest wrapper.
.DESCRIPTION
    Automatically locates Visual Studio (18/2022) vcvars64.bat, bundled CMake/CTest/Ninja,
    CUDA Toolkit nvcc, and optional sccache (sharing %SCCACHE_DIR% across git worktrees),
    then configures, builds, and optionally runs 2-tier CTest presets.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\dev_build.ps1 -Preset ninja-muse -InnerOnly -RunTests
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\dev_build.ps1 -Preset ninja-release -InnerOnly -RunTests
#>
[CmdletBinding()]
param(
    [ValidateSet("ninja-release", "ninja-muse", "ninja-qwen4", "ninja-nano", "ninja-flash-next", "ninja-core")]
    [string]$Preset = "ninja-release",
    [switch]$InnerOnly,
    [switch]$RunTests,
    [string]$TestLabel = "inner",
    [switch]$NoSccache,
    [switch]$ShowSccacheStats,
    [string]$CudaArch = "120a"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot

# 1. Locate Visual Studio installation (vswhere first, then standard paths)
$vsRoot = $null
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vsRoot = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
}
if (-not $vsRoot) {
    foreach ($ver in @("18", "2022")) {
        foreach ($ed in @("Community", "Professional", "Enterprise", "BuildTools")) {
            $cand = "C:\Program Files\Microsoft Visual Studio\$ver\$ed"
            if (Test-Path "$cand\VC\Auxiliary\Build\vcvars64.bat") { $vsRoot = $cand; break }
        }
        if ($vsRoot) { break }
    }
}
if (-not $vsRoot -or -not (Test-Path "$vsRoot\VC\Auxiliary\Build\vcvars64.bat")) {
    throw "Visual Studio C++ Build Tools (vcvars64.bat) not found."
}
$vcvars = "$vsRoot\VC\Auxiliary\Build\vcvars64.bat"

# 2. Locate CMake, CTest, Ninja (PATH first, then VS CommonExtensions)
$cmakeDir = $null
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $cand = "$vsRoot\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
    if (Test-Path "$cand\cmake.exe") { $cmakeDir = $cand }
}
$ninjaDir = $null
if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) {
    $cand = "$vsRoot\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
    if (Test-Path "$cand\ninja.exe") { $ninjaDir = $cand }
}

# 3. Locate CUDA bin if nvcc not already on PATH
$cudaBin = $null
if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    foreach ($cver in @("13.2", "13.1", "13.0", "12.8")) {
        $cand = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v$cver\bin"
        if (Test-Path "$cand\nvcc.exe") { $cudaBin = $cand; break }
    }
}

# 4. Shared sccache directory across git worktrees (respects existing SCCACHE_DIR)
$sccacheBin = $null
if (-not $NoSccache -and -not (Get-Command sccache -ErrorAction SilentlyContinue)) {
    foreach ($scand in @(
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links",
        "$env:USERPROFILE\.cargo\bin",
        "$env:USERPROFILE\scoop\shims"
    )) {
        if (Test-Path "$scand\sccache.exe") { $sccacheBin = $scand; break }
    }
}
$sccacheDir = $env:SCCACHE_DIR
if (-not $sccacheDir -and -not $NoSccache) {
    $sccacheDir = Join-Path $env:LOCALAPPDATA "sccache\phylotic"
}

$extraPathParts = @()
if ($cmakeDir)   { $extraPathParts += $cmakeDir }
if ($ninjaDir)   { $extraPathParts += $ninjaDir }
if ($cudaBin)    { $extraPathParts += $cudaBin }
if ($sccacheBin) { $extraPathParts += $sccacheBin }
$extraPath = ($extraPathParts -join ";")

$sccacheArg = if ($NoSccache) { "-DPHYLOTIC_USE_SCCACHE=OFF" } else { "-DPHYLOTIC_USE_SCCACHE=AUTO" }
$buildTarget = if ($InnerOnly) { "--target phylotic-inner" } else { "" }
$buildDir = Join-Path $repoRoot "build\$Preset"

$batLines = @(
    "@echo off",
    "call `"$vcvars`" >nul || exit /b 1"
)
if ($extraPath) {
    $batLines += "set `"PATH=$extraPath;%PATH%`""
}
if ($sccacheDir -and -not $NoSccache) {
    $batLines += "set `"SCCACHE_DIR=$sccacheDir`""
}
$batLines += "cmake --preset $Preset -DCUDA_ARCH=$CudaArch $sccacheArg || exit /b 1"
$batLines += "cmake --build `"$buildDir`" $buildTarget || exit /b 1"
if ($RunTests) {
    $batLines += "ctest --test-dir `"$buildDir`" --output-on-failure -j4 -L $TestLabel || exit /b 1"
}
if ($ShowSccacheStats) {
    $batLines += "where sccache >nul 2>&1 && sccache --show-stats"
}

$tmpBat = Join-Path $env:TEMP ("phylotic_dev_build_" + [guid]::NewGuid().ToString("N") + ".bat")
try {
    Set-Content -Path $tmpBat -Value ($batLines -join "`r`n") -Encoding ASCII
    Push-Location $repoRoot
    try {
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        cmd /c "`"$tmpBat`""
        $rc = $LASTEXITCODE
        $sw.Stop()
        Write-Host ("[dev_build] Preset=$Preset InnerOnly=$InnerOnly RunTests=$RunTests elapsed={0:N2}s exit={1}" -f $sw.Elapsed.TotalSeconds, $rc) -ForegroundColor Cyan
        if ($rc -ne 0) { exit $rc }
    } finally {
        Pop-Location
    }
} finally {
    Remove-Item -Force $tmpBat -ErrorAction SilentlyContinue
}
