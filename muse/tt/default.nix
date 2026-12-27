# The Muse TT runtime uses the reconstructed public base OCI, without the Qwen serving layer.
{ pkgs, ttImage, ttBundle ? import ../../tt-bundle { inherit pkgs ttImage; } }:
let
  source = pkgs.lib.fileset.toSource {
    root = ./.;
    fileset = pkgs.lib.fileset.unions [ ./src ./entrypoint.py ./release.json ];
  };
  imageFor =
    base:
    pkgs.runCommand "muse-glimmer-1.5-tt-image" {
      nativeBuildInputs = [ pkgs.python3 ];
      passthru = { inherit base; };
    } ''
      python3 -I ${./build_image.py} --base ${base} --oci-helpers ${../../tt-bundle} \
        --source ${source} --out "$out"
    '';
  fixture = pkgs.runCommand "muse-tt-fixture" { nativeBuildInputs = [ pkgs.python3 ]; } ''
    mkdir -p root/opt/venv
    python3 -I ${../../tt-bundle/mkbundle.py} stub-base --root root --whiteout /opt/unused --repeat-last-layer --out "$out"
  '';
  fixtureImage = imageFor fixture;
  ttModelPython = ttBundle.tt-model.pythonModule.withPackages (_: [ ttBundle.tt-model ]);
  bundleFor =
    image:
    pkgs.runCommand "muse-glimmer-1.5-tt-bundle" { nativeBuildInputs = [ ttModelPython ]; } ''
      python -I ${./build_bundle.py} build --source ${source} --image ${image} \
        --base-lock ${../../tt-image/images/pk3r-b0332226/sources.lock.json} \
        --oci-helpers ${../../tt-bundle} --license ${../../LICENSE} --out "$out"
    '';
in
rec {
  image = imageFor ttImage.image;
  bundle = bundleFor image;
  fixtureBundle = bundleFor fixtureImage;
  check = pkgs.runCommand "muse-tt-offline-check" { nativeBuildInputs = [ ttModelPython ]; } ''
    python -I ${./test_release.py} ${source} ${fixtureImage}
    python -I ${./build_bundle.py} check ${fixtureBundle}
    touch "$out"
  '';
}
