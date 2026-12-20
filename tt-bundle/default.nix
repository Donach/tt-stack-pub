# The tt-cli bundle of the production TT prefill server, and the pinned tt-cli / tt-model to check it with.
#
#   nix build -f tt-bundle bundle -o result-bundle        # full bundle: needs the tt-image `image-serve` build
#   nix build -f tt-bundle bundle-stub                     # the same bundle on a small stub base image (tests)
#   nix build -f tt-bundle tt-cli                          # `tt` 1.3.1, using the tt-model below
#
# From the flake: packages.tt-bundle, checks.tt-bundle (nix/tests/tt-bundle.nix).
{
  pkgs ? import (builtins.fetchTree {
    type = "github";
    owner = "NixOS";
    repo = "nixpkgs";
    rev = "a7868a727837f3c09cee2ce0ca671c76b1589fed";
  }) { system = "x86_64-linux"; },
  lib ? pkgs.lib,
  # The base image: tt-image/ target image-serve, an OCI layout written by mkimage.py.
  ttImage ? import ../tt-image/nix/image/image.nix { },
  # Python set for tt-model and tt-cli. Their own pins need huggingface-hub >= 1.32 (tt-model; its uv.lock has
  # 2.2.0) and typer >= 0.27.2 (tt-cli 1.3.1). The flake's nixpkgs (a7868a72) has huggingface-hub 1.30.0 and
  # typer 0.25.1, so the tools use this nixpkgs revision, which has huggingface-hub 2.4.0 and typer 0.27.2.
  # Only the checking tools come from it; the bundle content does not depend on it.
  toolsPkgs ? import (builtins.fetchTree {
    type = "github";
    owner = "NixOS";
    repo = "nixpkgs";
    rev = "1e69be93f90631933f1b6cb823bc985c152d2575";
    narHash = "sha256-HMxPvn+E8xe2pPmMSAfY5wTMsLiTMo8adcwFCTZ0T9A=";
  }) { system = "x86_64-linux"; },
}:
let
  py = toolsPkgs.python3Packages;
  release = builtins.fromJSON (builtins.readFile ./release.json);

  # tt-model (tenstorrent/tt-model-manager): the commit tt-cli 1.3.1 pins in its supplement.toml
  # ([tools.tt-model] golden_version). Python package `tt_kernel`, command `tt-model`.
  tt-model = py.buildPythonPackage {
    pname = "tt-model";
    version = "0.1.0-unstable-2026-11-30";
    pyproject = true;
    src = toolsPkgs.fetchFromGitHub {
      owner = "tenstorrent";
      repo = "tt-model-manager";
      rev = "d121c509cc703dc14cbafa7cc18ff4be56de0586";
      hash = "sha256-/Ie4pZOAHZV2y9eHvlSe9YIUbB1a/MTzyY32mp+1SVM=";
    };
    build-system = [ py.setuptools py.wheel ];
    dependencies = with py; [ huggingface-hub typer rich pydantic packaging pyyaml ];
    pythonImportsCheck = [ "tt_kernel" "tt_kernel.container_cli" ];
    meta.license = lib.licenses.asl20;
    meta.mainProgram = "tt-model";
  };

  # tt-cli (`tt`), PyPI wheel. It normally installs tt-model itself with `uv tool install`; here
  # TT_TOOL_BIN_TT_MODEL points it at the tt-model above, so nothing is fetched at run time.
  tt-cli = py.buildPythonApplication {
    pname = "tenstorrent";
    version = "1.3.1";
    format = "wheel";
    src = toolsPkgs.fetchurl {
      url = "https://files.pythonhosted.org/packages/91/df/031a034a1d6d62ac4e2a1dcbd6d0809003d4ac296688e7bebb9da5518f1f/tenstorrent-1.3.1-py3-none-any.whl";
      hash = "sha256-avaxfYEdVA16LCUbK4Wd6SG7zYNgtzQLDDTGwMCtz1s=";
    };
    dependencies = with py; [ httpx huggingface-hub packaging platformdirs rich tomlkit typer uv ];
    makeWrapperArgs = [ "--set-default" "TT_TOOL_BIN_TT_MODEL" "${tt-model}/bin/tt-model" ];
    pythonImportsCheck = [ "tenstorrent" ];
    meta.license = lib.licenses.asl20;
    meta.mainProgram = "tt";
  };

  python = py.python.withPackages (_: [ tt-model ]);

  inputs = {
    release = ./release.json;
    entrypoint = ./entrypoint.py;
    mkbundle = ./mkbundle.py;
    validate = ./validate.py;
    tests = ./test_entrypoint.py;
    notice = ./NOTICE;
    license = ../LICENSE;
    env = ../configs/tt-serving.env;
    args = ../configs/tt-serving.args.json;
    configs = lib.fileset.toSource {
      root = ../configs;
      fileset = lib.fileset.unions [ ../configs/tt-serving.env ../configs/tt-serving.args.json ];
    };
    ttImageSrc = lib.fileset.toSource {
      root = ../tt-image;
      fileset = lib.fileset.unions [
        ../tt-image/serve
        ../tt-image/patches
        ../tt-image/bench/probes
        ../tt-image/pins.json
        ../tt-image/images/pk3r-b0332226/sources.lock.json
        ../tt-image/nix/image/venv-lock.json
      ];
    };
  };

  # A small stand-in for image-serve (same layout shape, a python3 so the image can run its entrypoint, a
  # /opt/tt-metal-src tree and a whiteout) for tests that must not depend on the 2-hour tt-image build.
  stubBase = pkgs.runCommand "tt-bundle-stub-base" { nativeBuildInputs = [ pkgs.python3 ]; } ''
    mkdir -p root/opt/tt-metal-src/models/demos/blackhole/qwen36/tt root/opt/tt-metal-src/removed/sub \
      root/opt/venv/bin root/nix/store root/bin root/tmp
    echo "# stub" > root/opt/tt-metal-src/models/demos/blackhole/qwen36/tt/model.py
    for p in $(cat ${pkgs.closureInfo { rootPaths = [ pkgs.python3Minimal pkgs.busybox ]; }}/store-paths); do
      cp -a $p root/nix/store/
    done
    ln -s ${pkgs.python3Minimal}/bin/python3 root/opt/venv/bin/python3
    ln -s ${pkgs.python3Minimal}/bin/python3 root/bin/python3
    ln -s ${pkgs.busybox}/bin/sh root/bin/sh
    chmod 1777 root/tmp
    python3 -I ${inputs.mkbundle} stub-base --root root --whiteout /opt/tt-metal-src/removed --out $out
  '';

  mkServing =
    base:
    pkgs.runCommand "tt-bundle-serving.json" { nativeBuildInputs = [ pkgs.python3 ]; } ''
      python3 -I ${inputs.mkbundle} serving --release ${inputs.release} --env ${inputs.env} \
        --args ${inputs.args} --base ${base} --out $out
    '';

  mkImage =
    { base, expectBase ? null }:
    pkgs.runCommand "${release.name}-image"
      {
        nativeBuildInputs = [ pkgs.python3 ];
        # the layout symlinks the base image's layers: keep it alive with the result
        passthru = { inherit base; };
      }
      ''
        python3 -I ${inputs.mkbundle} image --base ${base} --release ${inputs.release} \
          --serving ${mkServing base} --entrypoint ${inputs.entrypoint} --out $out \
          ${lib.optionalString (expectBase != null) "--expect-base-config ${expectBase}"}
      '';

  mkBundle =
    { base, expectBase ? null }:
    let
      image = mkImage { inherit base expectBase; };
      serving = mkServing base;
      bundle = pkgs.runCommand release.name
        {
          nativeBuildInputs = [ python ];
          passthru = { inherit image serving; };
        }
        ''
          python -I ${inputs.mkbundle} bundle --image ${image} --release ${inputs.release} \
            --serving ${serving} --entrypoint ${inputs.entrypoint} \
            --serve-files ${inputs.ttImageSrc}/serve/files.json --tt-image ${inputs.ttImageSrc} \
            --venv-lock ${inputs.ttImageSrc}/nix/image/venv-lock.json --pins ${inputs.ttImageSrc}/pins.json \
            --sources-lock ${inputs.ttImageSrc}/images/pk3r-b0332226/sources.lock.json \
            --license ${inputs.license} --notice ${inputs.notice} --out $out
        '';
    in
    bundle;

  # Run tt-model's checks (validate.py) on a bundle; reads every image blob, so on the full bundle it takes a while.
  mkValidate =
    bundle:
    pkgs.runCommand "${bundle.name}-validate" { nativeBuildInputs = [ python ]; } ''
      export HOME=$TMPDIR
      python -I ${inputs.validate} ${bundle} --configs ${inputs.configs} | tee $out
    '';

  bundle = mkBundle {
    base = ttImage.image-serve;
    expectBase = release.base_image.config;
  };
  bundle-stub = mkBundle { base = stubBase; };
in
{
  inherit
    tt-model
    tt-cli
    python
    stubBase
    bundle
    bundle-stub
    inputs
    ;
  image = bundle.image;
  validate = mkValidate bundle;
  validate-stub = mkValidate bundle-stub;
}
