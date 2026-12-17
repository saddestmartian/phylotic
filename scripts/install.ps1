# Phylotic One-Command Windows Installer (RTX 5090 / Blackwell sm_120a)
# Usage: powershell -ExecutionPolicy Bypass -File scripts\install.ps1
$ErrorActionPreference = "Stop"

Write-Host "=== Phylotic Installer (Windows / CUDA sm_120a) ===" -ForegroundColor Cyan

# 1. Locate Visual Studio vcvars64.bat
$vcvars = $null
foreach ($ver in @("18", "2022")) {
    foreach ($ed in @("Community", "Professional", "Enterprise", "BuildTools")) {
        $cand = "C:\Program Files\Microsoft Visual Studio\$ver\$ed\VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $cand) { $vcvars = $cand; break }
    }
    if ($vcvars) { break }
}
if (-not $vcvars) {
    throw "Visual Studio C++ Build Tools (vcvars64.bat) not found. Install VS 2022/18 with 'Desktop development with C++'."
}
Write-Host "[OK] Found MSVC: $vcvars" -ForegroundColor Green

# 2. Locate nvcc
$nvcc = (Get-Command nvcc -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
if (-not $nvcc) {
    foreach ($cver in @("13.2", "13.1", "13.0", "12.8")) {
        $cand = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v$cver\bin\nvcc.exe"
        if (Test-Path $cand) { $nvcc = $cand; break }
    }
}
if (-not $nvcc) {
    throw "CUDA nvcc.exe not found. Install CUDA Toolkit 13.0+ for Blackwell sm_120a."
}
Write-Host "[OK] Found NVCC: $nvcc" -ForegroundColor Green

# 3. Build phylotic-server.exe
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    cmd /c "scripts\build_windows.bat"
    if ($LASTEXITCODE -ne 0) { throw "Build failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}

# 4. Install to %LOCALAPPDATA%\Phylotic\bin and add to User PATH
$installBin = Join-Path $env:LOCALAPPDATA "Phylotic\bin"
New-Item -ItemType Directory -Force -Path $installBin | Out-Null
Copy-Item -Force (Join-Path $repoRoot "build\phylotic-server.exe") (Join-Path $installBin "phylotic-server.exe")
Write-Host "[OK] Installed phylotic-server.exe -> $installBin\phylotic-server.exe" -ForegroundColor Green

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not ($userPath -split ";" | Where-Object { $_ -ieq $installBin })) {
    [Environment]::SetEnvironmentVariable("Path", "$userPath;$installBin", "User")
    Write-Host "[OK] Added $installBin to your User PATH (open a new terminal to use 'phylotic-server')." -ForegroundColor Yellow
}

Write-Host "`nDone! Install the unified CLI with 'pip install -e .[hf]' and run 'phylotic --help'." -ForegroundColor Cyan
