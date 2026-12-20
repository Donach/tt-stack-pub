{
  lib,
  tt-smi,
  tt-umd,
}:

# tt-smi from nixpkgs, with one fix in its tt-umd dependency.
#
# At the pinned nixpkgs, Python 3.14's pyconfig.h defines _POSIX_C_SOURCE and _XOPEN_SOURCE
# again after glibc set them. tt-umd 0.9.6 builds with warnings as errors, so the build
# fails. This turns warnings-as-errors off, as nixpkgs did later (tt-umd 0.9.12).
# Production used the same override. tt-host.nix also gives this tt-smi to tt-system-tools.
tt-smi.override {
  tt-umd = tt-umd.overrideAttrs (old: {
    cmakeFlags = (old.cmakeFlags or [ ]) ++ [ (lib.cmakeBool "CMAKE_COMPILE_WARNING_AS_ERROR" false) ];
  });
}
