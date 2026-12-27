{
  pkgs,
  lib,
  src,
  vllm-env,
  marlinVariants ? [ "v3" ],
  rtxoptSource ? null,
  fastDflash2 ? false,
}:

# The native sm_86 kernels of rtxopt, built from the sources in rtx/rtxopt.
#
# The production binaries were made with nvcc 13.4.92 and GCC 16.2.0, with
# the CUDA runtime 13.0.96 headers of the venv (the venv's torch is cu130).
# This file uses the same parts from nixpkgs:
#   nvcc       cudaPackages_13_4.cuda_nvcc (13.4.92, host compiler GCC 16.2.0)
#   cudart     cudaPackages_13_0.cuda_cudart (13.0.96, the venv's version)
#   crt        cudaPackages_13_4.cuda_crt (13.4.92, the venv's nvidia-cuda-crt)
#   cccl       the CCCL that nvcc 13.4 includes (13.3.4.3.1, the venv's version)
# nvcc 13.4 with cudart 13.0 headers needs -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK,
# as in production (NVCC_APPEND_FLAGS of the decode service).
#
# Output layout (the paths that the rtxopt Python modules read):
#   libfastdeq_native.so                                RTXOPT_K8V4_FASTDEQ_*
#   libfast_draft_topk.so                               RTXOPT_FAST_DRAFT_TOPK
#   marlin_f16acc/build/rtxopt_marlin_<v>/rtxopt_marlin_<v>.so   RTXOPT_MARLIN_F16ACC=<v>
#   fi_ipc_rtx/prebuilt/pcie_ipc_comm_rtx_bw80_v3.so(.sha256)    RTXOPT_AR_Q8_SO
let
  nvccPkgs = pkgs.cudaPackages_13_4;
  rtPkgs = pkgs.cudaPackages_13_0;
  nvcc = nvccPkgs.cuda_nvcc;
  cudart = rtPkgs.cuda_cudart;
  crt = nvccPkgs.cuda_crt;
  # Header and library flags: crt first (cuda_runtime.h 13.0 includes crt/*.h).
  cudaInc = "-I${crt}/include -I${cudart}/include";
  cc = nvccPkgs.backendStdenv.cc;
  # Only rtx/rtxopt goes into the build inputs, so an edit elsewhere in the
  # repository does not rebuild the kernels.
  rtxopt =
    if rtxoptSource != null then
      rtxoptSource
    else
      builtins.path {
        path = "${src}/rtx/rtxopt";
        name = "rtxopt-src";
      };
  arch = "-gencode=arch=compute_86,code=sm_86";
  ctkCheck = "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK";

  # Wheels from the venv lock: the FlashInfer headers and CCCL copy, and the
  # tvm-ffi headers, which the all-reduce module compiles against.
  locked = lib.importJSON ../vllm-env/wheels.json;
  wheel =
    name:
    let
      w = lib.findFirst (x: x.name == name) (throw "wheels.json has no ${name}") locked;
    in
    pkgs.fetchurl {
      name = w.filename;
      inherit (w) url sha256;
    };
  unpackWheel =
    name:
    pkgs.runCommand "${name}-unpacked" { nativeBuildInputs = [ pkgs.unzip ]; } ''
      mkdir -p $out
      unzip -q ${wheel name} -d $out
    '';
  flashinfer = unpackWheel "flashinfer-python";
  tvmFfi = unpackWheel "apache-tvm-ffi";

  nvccBuild =
    name: script:
    pkgs.stdenvNoCC.mkDerivation {
      inherit name;
      dontUnpack = true;
      nativeBuildInputs = [
        nvcc
        pkgs.patchelf
      ];
      buildPhase = ''
        runHook preBuild
        export HOME=$TMPDIR
        nvcc --version | tail -2
        ${script}
        runHook postBuild
      '';
      dontInstall = true;
      # Keep the binaries as the compiler wrote them (no strip), as in production.
      dontStrip = true;
      meta.platforms = [ "x86_64-linux" ];
    };

  # K8/bfp4 split-KV decode (k8v4.py through fastdeq_native.py). The build
  # line is the one in the head comment of fastdeq_native.cu.
  fastdeq = nvccBuild "rtxopt-fastdeq-native" ''
    mkdir -p $out
    nvcc -ccbin ${cc}/bin/g++ ${ctkCheck} \
      ${cudaInc} -L${cudart}/lib \
      -O3 -std=c++17 -arch=sm_86 --cudart shared -Xcompiler -fPIC \
      -shared -Xptxas=-v ${rtxopt}/fastdeq_native.cu -o $out/libfastdeq_native.so
  '';

  fastDflash2Conv = nvccBuild "rtxopt-fast-dflash2-conv" ''
    mkdir -p $out
    nvcc -ccbin ${cc}/bin/g++ ${ctkCheck} \
      ${cudaInc} -L${cudart}/lib -O3 -std=c++17 -arch=sm_86 -Xcompiler -fPIC \
      -shared ${rtxopt}/fast_dflash2_conv.cu -o $out/libfast_dflash2_conv.so
  '';

  # Two-stage draft top-k (draft_head_q.py). The production binary links the
  # static CUDA runtime (nvcc's default).
  fastDraftTopk = nvccBuild "rtxopt-fast-draft-topk" ''
    mkdir -p $out
    nvcc -ccbin ${cc}/bin/g++ ${ctkCheck} \
      ${cudaInc} -L${cudart}/lib \
      -O3 -std=c++17 -arch=sm_86 -Xcompiler -fPIC \
      -shared ${rtxopt}/fast_draft_topk.cu -o $out/libfast_draft_topk.so
  '';

  # The lossy int8/int4-wire PCIe-IPC all-reduce (RTXOPT_AR_Q8_SO). The flags
  # are the FlashInfer JIT flags that fi_ipc_rtx/build-q8.sh records. The
  # tvm-ffi symbols stay undefined: tvm_ffi.load_module resolves them in the
  # serving process. fi_ipc_rtx.py refuses the module unless <so>.sha256
  # holds its sha256, so the build writes that file.
  arBw80v3 = nvccBuild "rtxopt-ar-bw80-v3" ''
    FD=${flashinfer}/flashinfer/data
    TVM=${tvmFfi}/tvm_ffi
    DLPACK=$(dirname "$(find $TVM -path '*dlpack/dlpack.h' | head -1)")/..
    NAME=pcie_ipc_comm_rtx_bw80_v3
    mkdir -p $out/fi_ipc_rtx/prebuilt
    nvcc -ccbin ${cc}/bin/g++ ${ctkCheck} \
      -std=c++17 -O3 -DNDEBUG -use_fast_math -shared -Xcompiler -fPIC \
      --expt-relaxed-constexpr -static-global-template-stub=false ${arch} -Xptxas -v \
      -D_GLIBCXX_USE_CXX11_ABI=1 -DFLASHINFER_ENABLE_FP8_E8M0 -DFLASHINFER_ENABLE_FP4_E2M1 -DFLASHINFER_ENABLE_F16 \
      -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3 -DFLASHINFER_ENABLE_FP8_E5M2 \
      -I${rtxopt}/fi_ipc_rtx -I"$FD/cccl/cub" -I"$FD/cccl/libcudacxx/include" -I"$FD/cccl/thrust" \
      -isystem ${crt}/include -isystem ${cudart}/include \
      -isystem "$TVM/include" -isystem "$DLPACK" -isystem "$FD/include" -isystem "$FD/csrc" \
      -L${cudart}/lib -lcudart \
      -o $out/fi_ipc_rtx/prebuilt/$NAME.so ${rtxopt}/fi_ipc_rtx/pcie_ipc_all_reduce_rtx_bw80_v3.cu
    (cd $out/fi_ipc_rtx/prebuilt && sha256sum $NAME.so > $NAME.so.sha256)
  '';

  # CUDA_HOME for the torch C++ extension build: the same tree as the
  # decode's CUDA_HOME (headers and libraries of the venv's CUDA 13 wheels),
  # with the nixpkgs nvcc 13.4.92 in bin/ (the venv's nvcc 13.4.92 is a
  # foreign binary that cannot run in the build sandbox).
  venvCu13 = "${vllm-env}/${vllm-env.cu13}";
  buildCudaHome = pkgs.runCommand "rtxopt-build-cuda-home" { } ''
    mkdir -p $out/lib64
    ln -s ${nvcc}/bin $out/bin
    ln -s ${nvcc}/nvvm $out/nvvm
    ln -s ${venvCu13}/include $out/include
    for f in ${venvCu13}/lib/*; do ln -s "$f" $out/lib64/; done
    ln -s libcudart.so.13 $out/lib64/libcudart.so
  '';

  # FP16-accumulate int4 Marlin GEMM (marlin_f16acc.py), a torch C++/CUDA
  # extension built by marlin_f16acc/build.py with the venv's torch.
  marlin = pkgs.stdenv.mkDerivation {
    name = "rtxopt-marlin-f16acc";
    dontUnpack = true;
    nativeBuildInputs = [
      pkgs.ninja
      pkgs.which
    ];
    dontStrip = true;
    buildPhase = ''
      runHook preBuild
      export HOME=$TMPDIR
      cp -r ${rtxopt}/marlin_f16acc marlin_f16acc
      chmod -R u+w marlin_f16acc
      export CUDA_HOME=${buildCudaHome}
      export PATH=${buildCudaHome}/bin:${cc}/bin:$PATH
      export CC=${cc}/bin/gcc CXX=${cc}/bin/g++
      export NVCC_APPEND_FLAGS=${ctkCheck}
      export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=$NIX_BUILD_CORES
      export LD_LIBRARY_PATH=${pkgs.stdenv.cc.cc.lib}/lib
      ${vllm-env}/bin/python3.12 marlin_f16acc/build.py \
        --variants ${lib.concatStringsSep "," marlinVariants} --out $TMPDIR/build
      runHook postBuild
    '';
    installPhase = ''
      runHook preInstall
      for v in ${lib.concatStringsSep " " marlinVariants}; do
        install -Dm755 $TMPDIR/build/rtxopt_marlin_$v/rtxopt_marlin_$v.so \
          $out/marlin_f16acc/build/rtxopt_marlin_$v/rtxopt_marlin_$v.so
      done
      runHook postInstall
    '';
    meta.platforms = [ "x86_64-linux" ];
  };
in
pkgs.symlinkJoin {
  name = "rtxopt-native-source";
  paths = [
    fastdeq
    fastDraftTopk
    arBw80v3
    marlin
  ] ++ lib.optional fastDflash2 fastDflash2Conv;
  passthru = {
    inherit
      fastdeq
      fastDraftTopk
      arBw80v3
      marlin
      buildCudaHome
      ;
    kind = "source";
  };
  meta.description = "rtxopt native sm_86 kernels, built from source";
}
