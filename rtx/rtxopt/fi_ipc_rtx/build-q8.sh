#!/usr/bin/env bash
# Build pcie_ipc_comm_rtx_pace_q8_v1.so (lever RTXOPT_AR_Q8, rtx-ar-q8) on the DEV host or nixos, never on a card host.
#   tools/pd-split/rtx/rtxopt/fi_ipc_rtx/build-q8.sh [OUT_DIR]          (default: $SCRATCH or ./build-q8)
# Compiles pcie_ipc_all_reduce_rtx_q8.cu with FlashInfer's own JIT flags for this module (copied from the served
# pcie_ipc_comm_rtx_pace_v1 build.ninja on decode host: -O3 -use_fast_math, sm_86, CCCL/headers of flashinfer
# 0.7.0.post1, tvm-ffi 0.1.11 = the serving venv's versions) with nix CUDA 13.0 (libcudart.so.13, like torch cu130).
# tvm-ffi symbols stay undefined, as in the JIT build: tvm_ffi.load_module resolves them in the serving process.
# Writes OUT_DIR/pcie_ipc_comm_rtx_pace_q8_v1.so and .so.sha256 (fi_ipc_rtx.py refuses a .so whose sha256 differs).
# Ship both next to fi_ipc_rtx.py under prebuilt/:
#   scp OUT_DIR/pcie_ipc_comm_rtx_pace_q8_v1.so{,.sha256} <stage>/fi_ipc_rtx/prebuilt/
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-${SCRATCH:-$HERE/build-q8}}
mkdir -p "$OUT/wheels" "$OUT/src"
NAME=pcie_ipc_comm_rtx_pace_q8_v1
fetch() {  # url sha256 -> unpacked dir
  local url=$1 sha=$2 f="$OUT/wheels/$(basename "$1")"
  [ -s "$f" ] || curl -sSfL -o "$f" "$url"
  echo "$sha  $f" | sha256sum -c --quiet - || { echo "sha256 mismatch: $f"; exit 1; }
  local d="$OUT/src/$(basename "$1" .whl)"
  [ -d "$d" ] || { mkdir -p "$d" && (cd "$d" && python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall('.')" "$f"); }
  echo "$d"
}
TVM=$(fetch https://files.pythonhosted.org/packages/4d/18/95569107ee83619d61a3bb0d28743a0599f85c5161981e3e098c82c2b185/apache_tvm_ffi-0.1.11-cp312-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl \
  2843f084cdc94dedacd8b257a395a2b71b8a3dc7fc99711b148bf1d161983128)
FI=$(fetch https://files.pythonhosted.org/packages/00/7d/16237087a2af99086ef4ae9808dff9b24f0a4db4cfd673233836821a32e0/flashinfer_python-0.7.0.post1-py3-none-any.whl \
  c7adf826568d61fc1b7d3aadd4cae387a35a138bfc08e2deca2f34ecfa280716)
FD=$FI/flashinfer/data
DLPACK=$(dirname "$(find "$TVM/tvm_ffi" -path '*dlpack/dlpack.h' | head -1)")/..
export NIXPKGS_ALLOW_UNFREE=1
p() { nix build --impure --no-link --print-out-paths "nixpkgs#cudaPackages_13_0.$1" 2>/dev/null | grep -v -- '-man$' | head -1; }
NVCC=$(p cuda_nvcc)/bin/nvcc CUDART=$(p cuda_cudart) CC=$(p backendStdenv.cc)/bin CRT=$(p cuda_crt)
"$NVCC" --version | tail -2
"$NVCC" -ccbin "$CC/g++" -std=c++17 -O3 -DNDEBUG -use_fast_math -shared -Xcompiler -fPIC \
  --expt-relaxed-constexpr -static-global-template-stub=false -gencode=arch=compute_86,code=sm_86 -Xptxas -v \
  -D_GLIBCXX_USE_CXX11_ABI=1 -DFLASHINFER_ENABLE_FP8_E8M0 -DFLASHINFER_ENABLE_FP4_E2M1 -DFLASHINFER_ENABLE_F16 \
  -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3 -DFLASHINFER_ENABLE_FP8_E5M2 \
  -I"$HERE" -I"$FD/cccl/cub" -I"$FD/cccl/libcudacxx/include" -I"$FD/cccl/thrust" \
  -isystem "$CRT/include" -isystem "$(dirname "$(dirname "$NVCC")")/include" -isystem "$CUDART/include" \
  -isystem "$TVM/tvm_ffi/include" -isystem "$DLPACK" -isystem "$FD/include" -isystem "$FD/csrc" \
  -L"$CUDART/lib" -L"$CUDART/lib/stubs" -lcudart -lcuda \
  -o "$OUT/$NAME.so" "$HERE/pcie_ipc_all_reduce_rtx_q8.cu" 2> "$OUT/ptxas.log" || { cat "$OUT/ptxas.log"; exit 1; }
grep -A2 "ipc_rsag_pace_q8_kernel" "$OUT/ptxas.log" | grep -E "registers|spill" | sort -u || true
(cd "$OUT" && sha256sum "$NAME.so" > "$NAME.so.sha256")
echo "so=$OUT/$NAME.so sha256=$(cut -d' ' -f1 "$OUT/$NAME.so.sha256")"
