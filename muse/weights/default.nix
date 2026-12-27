{ pkgs, vllm-env }:

pkgs.writeShellApplication {
  name = "muse-weights";
  text = ''
    # Use the same Torch, safetensors and Hub packages as the RTX release.
    export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:''${MUSE_DRIVER_LIB_DIR:-/run/opengl-driver/lib}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec "${vllm-env}/bin/python3.12" -B "${./prepare.py}" "$@"
  '';
}
