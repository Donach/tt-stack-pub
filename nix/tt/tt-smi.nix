{
  fetchFromGitHub,
  python3Packages,
  rustPlatform,
  nanobench,
  tt-smi,
  tt-umd,
}:

# tt-smi is maintained and reviewed in nixpkgs, and this adapter reuses that
# derivation. It moves only the versions, to the latest upstream release set,
# because nixpkgs lags tt-smi releases (production runs this set):
#
#   tt-smi   6.8.2   (nixpkgs a7868a72: 6.6.0)
#   pyluwen  0.10.0  (tt-smi 6.8.2 pins `pyluwen~=0.10.0`; nixpkgs a7868a72: 0.9.0)
#   tt-umd   0.9.17  (tt-smi 6.8.2 pins `tt-umd==0.9.17`; nixpkgs a7868a72: 0.9.6)
#
# The pins are tt-smi's own (pyproject.toml at the v6.8.2 tag), so the
# `pythonRelaxDeps` that nixpkgs keeps does not hide a version skew here.
# Builds against this flake's nixpkgs (a7868a72).
# Drop the override when nixpkgs ships 6.8.2 with these dependencies.
let
  version = "6.8.2";

  # tt-umd 0.9.17 asks CPM for nanobench 4.6.0 (header-only, microbenchmarks);
  # nixpkgs a7868a72 has 4.3.11 and CPM is offline here.
  nanobench' = nanobench.overrideAttrs (_old: {
    version = "4.6.0";
    src = fetchFromGitHub {
      owner = "martinus";
      repo = "nanobench";
      tag = "v4.6.0";
      hash = "sha256-FN/w20icNirj3ah0l7FNvG8ooZcAaZCKVtag9Rv7nn8=";
    };
    # 4.6.0 carries the CMake install and find_package fixes nixpkgs patched in.
    patches = [ ];
  });

  tt-umd' = (tt-umd.override { nanobench = nanobench'; }).overrideAttrs (old: {
    version = "0.9.17";
    src = fetchFromGitHub {
      owner = "tenstorrent";
      repo = "tt-umd";
      tag = "v0.9.17";
      hash = "sha256-vaKus3egW+YyNesB+AE24mtMbfI0jglSTuPQhl8RxCA=";
    };
    # The nixpkgs patches target older trees; 0.9.17 builds without them.
    patches = [ ];
    # Python's pyconfig.h redefines _POSIX_C_SOURCE/_XOPEN_SOURCE over glibc's, and
    # 0.9.17 turns warnings into errors by default (its README says to switch it off).
    cmakeFlags = old.cmakeFlags ++ [ "-DCMAKE_COMPILE_WARNING_AS_ERROR=OFF" ];
  });

  python3Packages' = python3Packages.overrideScope (
    _final: prev: {
      pyluwen = prev.pyluwen.overridePythonAttrs (old: rec {
        version = "0.10.0";
        src = fetchFromGitHub {
          owner = "tenstorrent";
          repo = "luwen";
          tag = "v${version}";
          hash = "sha256-J0SvCBsDi3GMvnwqgqGMUDvrSO+baznDhsfuvF44Ens=";
        };
        cargoDeps = rustPlatform.fetchCargoVendor {
          inherit (old) pname;
          inherit version src;
          hash = "sha256-vEuVxBGIJAyc8POy3EPTzTK5g5SE3QDZcnTnAb3b5k0=";
        };
        sourceRoot = "${src.name}/bind/pyluwen";
      });
    }
  );
in
(tt-smi.override {
  python3Packages = python3Packages';
  tt-umd = tt-umd';
}).overridePythonAttrs
  (_old: {
    inherit version;
    src = fetchFromGitHub {
      owner = "tenstorrent";
      repo = "tt-smi";
      tag = "v${version}";
      hash = "sha256-+NBoKdvoMTQt/1uMxRoYmHsL/kygWXrl3t7IJ5vIigA=";
    };
  })
