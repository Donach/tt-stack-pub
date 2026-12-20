{
  pkgs,
  lib,
}:

# The native rtxopt kernels as the production binaries, checked by sha256.
#
# prebuilt.json records the sha256 of each binary that production loaded.
# The binaries are not in this repository (they contain RUNPATH entries of
# the build host). If you have copies, add each one to the Nix store before
# you build, for example:
#   nix-store --add-fixed sha256 libfastdeq_native.so
# A file with a different sha256 is refused.
#
# The output has the same layout as native-source.nix.
let
  manifest = lib.importJSON ./prebuilt.json;
  fetch =
    f:
    pkgs.requireFile {
      name = baseNameOf f.path;
      inherit (f) sha256;
      message = ''
        rtxopt prebuilt kernel ${f.path} (sha256 ${f.sha256}) is not in the Nix store.
        This repository does not include the production binaries. Add your copy with:
          nix-store --add-fixed sha256 ${baseNameOf f.path}
        Or set services.tt-stack-pub.pd-decode.nativeKernels = "source" to build them from source.
      '';
    };
in
pkgs.runCommand "rtxopt-native-prebuilt"
  {
    passthru.kind = "prebuilt";
    meta.description = "rtxopt native sm_86 kernels: the production binaries, checked by sha256";
  }
  ''
    ${lib.concatMapStrings (f: ''
      install -Dm755 ${fetch f} $out/${f.path}
    '') manifest.files}
    # fi_ipc_rtx.py reads the expected sha256 from <so>.sha256.
    (cd $out/fi_ipc_rtx/prebuilt && sha256sum pcie_ipc_comm_rtx_bw80_v3.so > pcie_ipc_comm_rtx_bw80_v3.so.sha256)
  ''
