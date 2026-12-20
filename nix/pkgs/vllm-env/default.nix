{
  pkgs,
  lib ? pkgs.lib,
}:

# The Python 3.12 venv of the RTX decode: vLLM 0.32.0 (CUDA 13), torch 2.13,
# FlashInfer 0.7.0.post1 and their dependencies.
#
# wheels.json pins every wheel (name, version, PyPI URL, sha256). lock.py
# wrote it from the production venv. This derivation installs the wheels
# offline into a new venv. The wheels stay as PyPI shipped them: no patchelf,
# no strip, no shebang edits other than the edits pip makes. Binary wheels
# find their libraries at run time through nix-ld and the LD_LIBRARY_PATH
# that the pd-decode module sets.
#
# nixpkgs has no build of this vLLM version, so wheels.json is the pin for
# this venv, not the flake lock.

let
  python = pkgs.python312;
  locked = lib.importJSON ./wheels.json;

  wheelhouse = pkgs.linkFarm "pd-vllm-wheelhouse" (
    map (w: {
      name = w.filename;
      path = pkgs.fetchurl {
        name = w.filename;
        inherit (w) url sha256;
      };
    }) locked
  );

  # The install order is important.
  # 1. pip first: the new venv has an older bundled pip, and the entry-point
  #    scripts must come from the pinned pip (as in production).
  # 2. flashinfer-python last: it and torch_c_dlpack_ext both have a
  #    top-level build_backend.py, and production has the flashinfer copy.
  lastName = "flashinfer-python";
  byName = names: lib.filter (w: builtins.elem w.name names) locked;
  requirementsFor =
    ws:
    pkgs.writeText "pd-vllm-requirements.txt" (
      lib.concatMapStrings (w: "${w.name}==${w.version}\n") ws
    );
  first = requirementsFor (byName [ "pip" ]);
  rest = requirementsFor (lib.filter (w: w.name != "pip" && w.name != lastName) locked);
  last = requirementsFor (byName [ lastName ]);
in
pkgs.runCommand "pd-vllm-env-${python.version}"
  {
    dontFixup = true;
    dontStrip = true;
    dontPatchShebangs = true;
    passthru = {
      inherit wheelhouse python;
      sitePackages = "lib/python3.12/site-packages";
      # The CUDA 13 tree that the nvidia-* wheels install.
      cu13 = "lib/python3.12/site-packages/nvidia/cu13";
    };
    meta = {
      description = "vLLM 0.32.0 (CUDA 13) venv of the RTX decode, from pinned PyPI wheels";
      platforms = [ "x86_64-linux" ];
    };
  }
  ''
    ${python}/bin/python3.12 -m venv $out
    pip() {
      $out/bin/python3.12 -m pip install \
        --no-index --no-deps --no-cache-dir --disable-pip-version-check \
        --find-links ${wheelhouse} "$@"
    }
    pip --requirement ${first}
    pip --requirement ${rest}
    pip --requirement ${last}
  ''
