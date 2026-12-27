{
  pkgs,
  lib,
  src,
  vllm-env,
}:

let
  rtxoptSource = pkgs.runCommand "muse-rtxopt-source" { nativeBuildInputs = [ pkgs.patch ]; } ''
    cp -R ${src}/rtx/rtxopt $out
    chmod -R u+w $out
    cp -R ${./rtxopt}/. $out/
    patch --directory="$out" -p1 < ${./rtxopt-live.patch}
  '';
  native = import ../../nix/pkgs/rtxopt/native-source.nix {
    inherit pkgs lib src vllm-env rtxoptSource;
    fastDflash2 = true;
  };
  rtxopt = import ../../nix/pkgs/rtxopt {
    inherit pkgs lib src native rtxoptSource;
  };
  cu13 = "${vllm-env}/${vllm-env.cu13}";
  ffmpeg = pkgs.ffmpeg-headless;
  gcc = pkgs.cudaPackages_13_4.backendStdenv.cc;
in
pkgs.writeShellApplication {
  name = "muse-decode";
  runtimeInputs = [ pkgs.coreutils ];
  text = ''
    # Keep the CUDA wheel ABI, native modules and launcher in one closure.
    export MUSE_PYTHON="${vllm-env}/bin/python3.12"
    export MUSE_RTXOPT="${rtxopt}"
    export MUSE_CUDA_WHEELS="${cu13}"
    export MUSE_CC="${gcc}/bin/gcc" MUSE_CXX="${gcc}/bin/g++"
    export MUSE_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:${ffmpeg.lib}/lib"
    if [[ "''${1:-}" == smoke ]]; then
      shift
      export PATH="${lib.getBin ffmpeg}/bin:$PATH"
      exec "${vllm-env}/bin/python3.12" -B "${./.}/smoke.py" "$@"
    fi
    exec "${vllm-env}/bin/python3.12" -B "${./.}/launch.py" "$@"
  '';
  passthru = { inherit rtxopt native; };
}
