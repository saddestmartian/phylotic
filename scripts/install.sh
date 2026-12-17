#!/usr/bin/env bash
# Phylotic One-Command Linux Installer (Blackwell sm_120a)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_ARCH="${CUDA_ARCH:-120a}"
PREFIX="${PREFIX:-$HOME/.local/bin}"

echo "=== Phylotic Installer (Linux / CUDA sm_${CUDA_ARCH}) ==="
command -v nvcc >/dev/null || { echo "ERROR: nvcc not found. Install CUDA Toolkit 13.0+."; exit 1; }
command -v cmake >/dev/null || { echo "ERROR: cmake not found. Install CMake 3.24+."; exit 1; }

cmake -S "$REPO_ROOT" -B "$REPO_ROOT/build" -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH="$CUDA_ARCH"
cmake --build "$REPO_ROOT/build" -j"$(nproc)"

mkdir -p "$PREFIX"
install -m 755 "$REPO_ROOT/build/phylotic-server" "$PREFIX/phylotic-server"
echo "[OK] Installed phylotic-server -> $PREFIX/phylotic-server"
echo "Install the unified CLI with 'pip install -e .[hf]', then run: phylotic --help"
