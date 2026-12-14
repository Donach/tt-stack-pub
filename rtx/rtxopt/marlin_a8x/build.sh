#!/usr/bin/env bash
# Build librtxopt_a8x.so (lever RTXOPT_MARLIN_M32=a8x) on the DEV host or nixos, never on a card host.
# CUDA 13.0 from nixpkgs (matches the serving venv's torch 2.13+cu130 / libcudart.so.13); sm_86; plain C ABI
# (no torch headers), dynamically linked against libcudart.so.13, which the serving process already has loaded.
#   tools/pd-split/rtx/rtxopt/marlin_a8x/build.sh [OUT_DIR]      (default: $SCRATCH or ./build)
# Prints the .so path and its sha256. Copy to decode host:
#   scp OUT_DIR/librtxopt_a8x.so operator@decode-host:/srv/pd/pd-split/rtxopt/marlin_a8x/
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-${SCRATCH:-$HERE/build}}
mkdir -p "$OUT"
export NIXPKGS_ALLOW_UNFREE=1
p() { nix build --impure --no-link --print-out-paths "nixpkgs#cudaPackages_13_0.$1" 2>/dev/null | grep -v -- '-man$' | head -1; }
NVCC=$(p cuda_nvcc)/bin/nvcc CUDART=$(p cuda_cudart) CCCL=$(p cccl) CC=$(p backendStdenv.cc)/bin CRT=$(p cuda_crt)
"$NVCC" --version | tail -2
"$NVCC" -ccbin "$CC/g++" -O3 -std=c++17 -shared -Xcompiler -fPIC -gencode=arch=compute_86,code=sm_86 \
  -gencode=arch=compute_80,code=compute_80 -lineinfo --expt-relaxed-constexpr -Xptxas -v \
  -I"$CRT/include" -I"$(dirname "$(dirname "$NVCC")")/include" -I"$CUDART/include" -I"$CCCL/include" -L"$CUDART/lib" -cudart shared \
  -o "$OUT/librtxopt_a8x.so" "$HERE/csrc/rtxopt_a8x.cu" 2> "$OUT/ptxas.log" || { cat "$OUT/ptxas.log"; exit 1; }
grep -E "Function properties|registers|spill" "$OUT/ptxas.log" | grep -B1 -A1 -E "spill stores [1-9]|bytes stack frame, [1-9]" || true
echo "so=$OUT/librtxopt_a8x.so sha256=$(sha256sum "$OUT/librtxopt_a8x.so" | cut -d' ' -f1)"
readelf -d "$OUT/librtxopt_a8x.so" | grep NEEDED
